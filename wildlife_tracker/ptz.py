"""Discrete pan/tilt step planning from tracker proposals. Plans only, never device I/O.

Measured on this S340 (ptz-probe, 2026-10-02 UTC, one sample): one
`device.pan_and_tilt` LEFT/RIGHT is one fixed step that settles by itself, about
0.118–0.119 of the image width; LEFT moves content right; visible motion starts
1.5–1.8 s after the command (includes stream latency) and lasts ≤0.4 s; the
reverse step returned to the start. There is no stop command. ROTATE360 (0) is a
cruise and is never planned; presets/calibrate/settings are outside this module.

Closed loop (default): after a step, the next one waits until the commanded
motion is seen with the expected direction and size and the view is still
again. No observed motion, a mismatched shift or no settling locks the planner
for the session. Every plan is `executable=False`; the observer allowlist does
not contain pan_and_tilt.
"""
import math
from dataclasses import dataclass

# eufy-security-client PanTiltDirection; ROTATE360=0 deliberately absent.
DIRECTIONS = {"left": 1, "right": 2, "up": 3, "down": 4}
AXIS = {"left": ("pan", -1), "right": ("pan", 1), "up": ("tilt", -1), "down": ("tilt", 1)}


@dataclass(frozen=True)
class StepPolicy:
    closed_loop: bool = True       # False only for dry-run logs where the camera never moves
    step_interval: float = 2.5     # open-loop spacing: measured latency 1.5–1.8 s + motion + settle
    motion_timeout: float = 3.5    # closed loop: commanded motion must be seen by then
    settle_timeout: float = 2.0    # closed loop: still again within this after motion is first seen
    settle_frames: int = 2         # consecutive measurable still frames
    expected_step: float = .118    # measured pan content shift per step (normalized width)
    # Accept 0.35×–1.65× of expected_step, and this much cross-axis drift. Was 0.5×–1.5× and 0.03:
    # 2026-11-04 06:05 a verified-looking step (0.156 along) summed 0.034 across from one blurred,
    # low-response frame and locked following; night steps measure 0.13–0.16, daytime ones less.
    step_tolerance: float = .65
    maximum_cross_axis: float = .06
    # Widened 2026-10-30 from 8/3: a deer herd hit the 3-step excursion at 04:22, and all 8 returns verified.
    max_steps: int = 16            # per session (return steps are exempt)
    max_net_steps: int = 5         # excursion from the session start, per axis
    tilt_enabled: bool = False     # requires a measured tilt_expected_step
    tilt_expected_step: float = 0  # measured content shift per tilt step (normalized height); 0 = unknown
    max_up_steps: int = 0          # measured steps from the start view to the mechanical upper limit
    # Two pan steps in a row for an animal one step cannot catch; 0 = never. The second command must be this
    # long after the first: on the S340 (2026-12-29, once each) 0 s lost it, 0.5, 1.0 and 1.5 s did not.
    burst_spacing: float = 0
    burst_window: float = 1.2      # ...and not later than this: the first step shows from 1.4 s on
    # Chains: further commands, sideways and up/down mixed, before the first one shows; 0 = never. Each is chosen
    # from where the animal is by then, less the steps still on their way. S340, 2027-01-01: four chains of two
    # and four mixed commands 0.7 s apart were all carried out. At 3 fps the second frame comes after 0.67 s.
    chain_spacing: float = 0
    chain_same_tilt: float = 1.0   # between two commands up or down; closer together was never tried
    chain_window: float = 2.5      # no further command this long after the first one
    chain_aim: float = 1.05        # a further command only when still this many steps off: less would swing back
    chain_axis_steps: int = 2      # most commands the same way: of three pans 0.7 s apart only about 2.5 came
    # A step is worth it from this many expected steps off centre. Above 0.5 every step brings the animal
    # closer to the middle; the rest keeps a still animal from being stepped back and forth.
    centre_aim: float = .65
    next_step_seconds: float = 3.0  # from one step to the next: command, motion, verification (p50 3.1 s)
    speed_trust: float = .5         # share of the speed still expected for the step after this one
    edge_offset: float = .3         # from this far off the middle...
    edge_weight: float = 4          # ...the distance counts this much extra

    def __post_init__(self):
        if (isinstance(self.tilt_expected_step, bool) or not isinstance(self.tilt_expected_step, (int, float))
                or not math.isfinite(self.tilt_expected_step) or not 0 <= self.tilt_expected_step < .5):
            raise ValueError("tilt_expected_step must be 0 (unknown) or a measured fraction below 0.5")
        if isinstance(self.max_up_steps, bool) or not isinstance(self.max_up_steps, int) or not 0 <= self.max_up_steps <= 8:
            raise ValueError("max_up_steps must be 0–8")
        if not .5 < self.centre_aim < 1 or not 0 < self.edge_offset < .5 or not 0 <= self.speed_trust <= 1:
            raise ValueError("centre_aim must be between 0.5 and 1, edge_offset below 0.5 and speed_trust 0-1")
        for value in (self.burst_spacing, self.burst_window, self.next_step_seconds, self.edge_weight):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Burst settings must be finite and not negative")
        if self.burst_spacing and not self.burst_spacing < self.burst_window < self.motion_timeout:
            raise ValueError("burst_spacing must be below burst_window, and that below motion_timeout")
        for value in (self.chain_spacing, self.chain_same_tilt, self.chain_window, self.chain_aim):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Chain settings must be finite and not negative")
        if self.chain_spacing and not self.chain_spacing <= self.chain_same_tilt < self.chain_window < self.motion_timeout:
            raise ValueError("chain_spacing, chain_same_tilt, chain_window and motion_timeout must increase")
        if isinstance(self.chain_axis_steps, bool) or self.chain_axis_steps not in (1, 2):
            raise ValueError("chain_axis_steps must be 1 or 2")
        for value in (self.step_interval, self.motion_timeout, self.settle_timeout, self.expected_step,
                      self.step_tolerance, self.maximum_cross_axis):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("Step timing and geometry must be positive and finite")
        if self.step_tolerance >= 1 or self.expected_step >= .5:
            raise ValueError("Step geometry out of range")
        # 32 is also the limit Config accepts; a lower one here failed every session, not the start-up.
        for value, upper in ((self.max_steps, 32), (self.max_net_steps, 20), (self.settle_frames, 20)):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= upper:
                raise ValueError("Step budgets must be small positive integers")
        if not isinstance(self.tilt_enabled, bool) or not isinstance(self.closed_loop, bool):
            raise ValueError("Flags must be boolean")
        if self.tilt_enabled and self.closed_loop and self.tilt_expected_step == 0:
            raise ValueError("Closed-loop tilt needs a measured tilt_expected_step")


class StepPlanner:
    """One axis per step, bounded excursion, never while the view is moving or unknown."""
    def __init__(self, policy=None):
        self.policy = policy or StepPolicy()
        self.ledger = {"pan": 0, "tilt": 0}
        self.steps = 0
        self.last_step = -math.inf
        self.pending = None   # closed loop: the step whose motion has not yet been verified
        self.locked = None    # reason following stopped for this session
        self.up_limit = False # an UP step was accepted but the view provably did not move
        self.down_limit = False # ...or a DOWN step; how far down each camera goes was never measured
        self.measured = None  # the last finished step's measured shift, for the caller to log once
        self.burst_lost = False  # a second step in a row did not move the camera: single steps from then on

    def _output(self, reason, label=None):
        command = {"command": "device.pan_and_tilt", "direction": DIRECTIONS[label], "label": label} if label else None
        return {"command": command, "reason": reason, "ledger": dict(self.ledger), "steps": self.steps,
                "executable": False, "closed_loop": self.policy.closed_loop, "locked": self.locked}

    def _observe(self, now, camera):
        """Advance verification of the pending step; returns a blocking reason or None."""
        p, pending = self.policy, self.pending
        shift = (camera or {}).get("shift")
        moving = (camera or {}).get("moving")
        # Recorded with every outcome: a frame without a usable shift may hide part of the motion.
        pending["frames"] += 1
        pending["unknown"] += moving is None
        gap, missed = (camera or {}).get("gap"), (camera or {}).get("missed")
        pending["resolved"] += gap == "resolved"
        pending["unresolved"] += gap == "unresolved"
        seen = {"axis": pending["axis"], "frames": pending["frames"], "unknown_frames": pending["unknown"],
                "resolved_gaps": pending["resolved"], "commands": sum(map(abs, pending["moves"].values()))}
        if pending["onset"] is None:
            if moving or missed:  # missed: it moved during frames that could not be measured
                pending["onset"] = now
            else:
                pending["still"] += moving is False
                # An unknown frame proves nothing, unless the views before and after it were matched.
                pending["unmeasured"] = (moving is None or pending["unresolved"] > 0
                                         or (pending["unmeasured"] and gap != "resolved"))
            if pending["onset"] is None and now - pending["sent"] > p.motion_timeout:
                if (not pending["moves"]["pan"] and not pending["unmeasured"] and pending["still"] >= p.settle_frames
                        and (pending["delta"] < 0 or not pending["returning"])):  # the way back down is known to exist
                    # Mechanical limit (up: the slope opposite): the step did nothing. Not a fault.
                    self.ledger["tilt"] -= pending["moves"]["tilt"]
                    self.pending = None
                    if pending["delta"] < 0:
                        self.up_limit = True
                    else:
                        self.down_limit = True
                    return None
                self.measured = seen
                self.locked = "step_motion_not_observed"
                return self.locked
            if pending["onset"] is not None:
                pending["still"] = 0
        if pending["onset"] is not None:
            if shift is not None:
                pending["shift"] = [a + b for a, b in zip(pending["shift"], shift)]
            pending["still"] = pending["still"] + 1 if moving is False else 0
            if pending["still"] >= p.settle_frames:
                return self._verify(now, seen)
            # Two steps: the second one starts up to motion_timeout after its own command.
            late = pending["sent"] + p.motion_timeout if seen["commands"] > 1 else pending["onset"]
            if now - max(pending["onset"], late) > p.settle_timeout:
                self.measured = seen
                self.locked = "step_not_settled"
                return self.locked
        return "awaiting_step_motion" if pending["onset"] is None else "awaiting_step_settle"

    def _verify(self, now, seen):
        """The view is still again: did it move by what was sent? Returns a blocking reason or None."""
        p, pending = self.policy, self.pending
        sizes = {"pan": p.expected_step, "tilt": p.tilt_expected_step}
        # Content moves opposite to the view; positive is the way the commands went.
        along = {axis: pending["shift"][i] * (-1 if pending["moves"][axis] >= 0 else 1) for i, axis in enumerate(sizes)}
        sent = {axis: abs(count) for axis, count in pending["moves"].items()}
        mixed = all(sent.values())
        came, low = dict(sent), {}
        for axis, count in sent.items():
            # The last step before a mechanical limit may stop part-way; accept down to 0.2x for tilts.
            # In a chain a little must not pass for a step: the other axis drifts by up to 0.03.
            floor = .4 if mixed else .2 if axis == "tilt" else 1 - p.step_tolerance
            # A tilt's shift is measured short (0.8 of the step over two, 2027-01-01).
            low[axis] = sizes[axis] * (floor if count < 2 else 1.5 if axis == "pan" else 1.35) if count else 0
        short = [axis for axis, count in sent.items() if count and along[axis] < low[axis]]
        if short and sum(sent.values()) > 1:
            if now - pending["sent"] <= p.motion_timeout:
                return "awaiting_second_step"  # still, but the last step may only be late
            # It never came: the camera is not where the ledger says, but what it did was measured.
            for axis in short:
                came[axis] = sent[axis] - 1
                low[axis] = sizes[axis] * (1 - p.step_tolerance) if came[axis] else -p.maximum_cross_axis
                direction = 1 if pending["moves"][axis] > 0 else -1
                self.ledger[axis] -= direction
                self.burst_lost = True  # single steps from now on; those can also tell a mechanical limit
        high = {axis: sizes[axis] * count * (1 + p.step_tolerance) for axis, count in came.items()}
        first, total = pending["axis"], sum(sent.values())
        other = "tilt" if first == "pan" else "pan"
        self.pending = None
        self.measured = {**seen, "axis": first, "steps": sum(came.values()), "along": round(along[first], 4),
                         "across": round(abs(along[other]), 4), "accepted": [round(low[first], 4), round(high[first], 4)]}
        if mixed:
            self.measured["came"] = came
        for axis in sizes:
            if came[axis]:
                wrong = not low[axis] <= along[axis] <= high[axis]
            else:
                wrong = abs(along[axis]) > p.maximum_cross_axis * total
            # With a gap in the measurement a missing step may have been missed rather than not made.
            if wrong or (mixed and axis in short and pending["unresolved"]):
                self.locked = "step_shift_mismatch"
                return self.locked
        if came["tilt"] and not pending["returning"] and "tilt" not in short:  # off the limit it may have been at
            if pending["moves"]["tilt"] > 0:
                self.up_limit = False
            else:
                self.down_limit = False
        return None

    def _next_in_chain(self, decision, now, returning):
        """The command to send now although those before it have not been verified yet, or None."""
        p, pending = self.policy, self.pending
        if returning or now - pending["first"] > p.chain_window:
            pending["open"] = False
        if (not pending["open"] or now - pending["sent"] < p.chain_spacing or self.steps >= p.max_steps
                or decision.get("action") != "move" or not decision.get("aim")):
            return None
        sizes, aim = {"pan": p.expected_step, "tilt": p.tilt_expected_step}, {}
        for i, axis in enumerate(sizes):
            # What was sent and has not shown yet will still move the animal in the picture.
            way = 1 if pending["moves"][axis] >= 0 else -1
            coming = max(0, abs(pending["moves"][axis]) * sizes[axis] + way * pending["shift"][i])
            aim[axis] = decision["aim"][i] - way * coming
        label = self._towards_centre({**decision, "aim": list(aim.values())})[0]
        if not label:
            return None
        axis, delta = AXIS[label]
        count, last = pending["moves"][axis] * delta, pending["last"].get(axis, -math.inf)
        if (not 0 <= count < p.chain_axis_steps or aim[axis] * delta < p.chain_aim * sizes[axis]
                or (axis == "tilt" and now - last < p.chain_same_tilt)):
            return None
        self._add(label, now)
        return label

    def _add(self, label, now):
        """Count one more command before the ones already sent were verified."""
        axis, delta = AXIS[label]
        self.pending["moves"][axis] += delta
        self.pending["last"][axis] = self.pending["sent"] = self.last_step = now
        self.ledger[axis] += delta
        self.steps += 1

    def _chains(self):
        p = self.policy
        return bool(p.chain_spacing and p.closed_loop and p.tilt_enabled and not self.burst_lost)

    def _room_for_two(self, delta):
        p = self.policy
        return bool(p.burst_spacing and not self._chains() and p.closed_loop and not self.burst_lost and self.steps + 2 <= p.max_steps
                    and abs(self.ledger["pan"] + 2 * delta) <= p.max_net_steps)

    def _refused(self, label):
        """Why this camera cannot take a forward step this way, or None."""
        axis, delta = AXIS[label]
        if axis == "tilt" and not self.policy.tilt_enabled:
            return "tilt_disabled"
        if label == "up" and (self.up_limit or -self.ledger["tilt"] >= self.policy.max_up_steps):
            return "upper_limit"
        if label == "down" and self.down_limit:
            return "lower_limit"
        if abs(self.ledger[axis] + delta) > self.policy.max_net_steps:
            return "excursion_budget"
        return None

    def _towards_centre(self, decision):
        """(label, count, reason): the step that keeps the animal closest to the middle of the picture.

        Looks at two moments: when a step sent now shows, and when the one after it would, about 3 s later.
        Without the second one, a step towards an animal walking in looks good and then has to be undone.
        """
        p = self.policy
        aim, speed = decision["aim"], decision.get("speed") or (0, 0)
        sizes = (p.expected_step, p.tilt_expected_step)
        # Where it is without any step, then and later; it may stop, so the later moment trusts the speed less.
        later = [offset + v * p.next_step_seconds * p.speed_trust for offset, v in zip(aim, speed)]
        options, refusals = [((0, 0), None, 0, 0.0)], set()
        for label, (axis, delta) in AXIS.items():
            index = 0 if axis == "pan" else 1
            refused = self._refused(label)
            if refused:
                if aim[index] * delta >= p.centre_aim * sizes[index]:
                    refusals.add(refused)
                continue
            for count in (1, 2):
                # Two at once only after an animal that walks away: a still one can wait for a second step.
                if count == 2 and not (index == 0 and self._room_for_two(delta) and speed[0] * delta > 0):
                    continue
                shift = [0, 0]
                shift[index] = count * delta * sizes[index]
                # The price of a step, so that a still animal is stepped to only from centre_aim steps away.
                options.append((tuple(shift), label, count, 2 * (2 * p.centre_aim - 1) * count * sizes[index] ** 2))

        def missed(place, *shifts):
            left = [v - sum(shift[i] for shift in shifts) for i, v in enumerate(place)]
            # Leaving the picture ends the following, so the last stretch to the edge counts extra.
            return sum(v * v + p.edge_weight * max(0, abs(v) - p.edge_offset) ** 2 for v in left)

        cost, _, label, count = min(
            (missed(aim, first) + price + min(missed(later, first, second) + extra for second, _, _, extra in options),
             order, label, count)
            for order, (first, label, count, price) in enumerate(options))
        if label:
            return label, count, "step"
        return None, 0, min(refusals) if refusals else "nearest_to_centre"

    def cancel_second(self):
        """Following stopped between the commands of a pair or chain."""
        if self.pending:
            self.pending["second"] = self.pending["open"] = False

    def plan(self, decision, now, camera=None, returning=False):
        """returning=True: a reverse step toward the session start, exempt from the session step budget."""
        if not math.isfinite(now):
            raise ValueError("Step planning requires a finite timestamp")
        if self.locked:
            return self._output(self.locked)
        if self.pending:
            blocked = self._observe(now, camera)
            if self.pending and self.pending["second"]:
                waited = now - self.pending["sent"]
                aim = decision.get("aim")
                if (returning or self.pending["onset"] is not None or waited > self.policy.burst_window
                        or (aim and aim[0] * self.pending["delta"] < (1 + self.policy.centre_aim) * self.policy.expected_step)):
                    self.pending["second"] = False  # too late to be sure of it; one step is fine too
                elif waited >= self.policy.burst_spacing:
                    self.pending["second"] = False
                    self._add(self.pending["label"], now)
                    return self._output("second_step", self.pending["label"])
            elif self.pending and blocked != self.locked:
                label = self._next_in_chain(decision, now, returning)
                if label:
                    return self._output("second_step", label)
            if blocked:
                return self._output(blocked)
        if decision.get("action") != "move":
            return self._output("no_move_proposal")
        moving = (camera or {}).get("moving")
        if moving is None:
            return self._output("camera_motion_unknown")
        if moving:
            return self._output("camera_moving")
        if not self.policy.closed_loop and now - self.last_step < self.policy.step_interval:
            return self._output("step_interval")
        if self.steps >= self.policy.max_steps and not returning:
            return self._output("session_step_budget")
        if decision.get("aim") and not returning:
            label, count, reason = self._towards_centre(decision)
            if not label:
                return self._output(reason)
        else:  # a direction without a measured position: pan first, one step
            count = 1
            label = decision.get("horizontal")
            if label not in ("left", "right"):
                label = decision.get("vertical")
                if label not in ("up", "down"):
                    return self._output("no_axis")
            if returning and not self.policy.tilt_enabled and label in ("up", "down"):
                return self._output("tilt_disabled")
            refused = None if returning else self._refused(label)
            if refused:
                return self._output(refused)
        axis, delta = AXIS[label]
        if returning and abs(self.ledger[axis] + delta) >= abs(self.ledger[axis]):
            return self._output("not_toward_start")
        second = count == 2
        self.ledger[axis] += delta
        self.steps += 1
        self.last_step = now
        if self.policy.closed_loop:
            self.pending = {"label": label, "second": second, "open": self._chains(), "returning": returning,
                            "first": now, "sent": now, "axis": axis, "delta": delta,
                            "moves": {"pan": 0, "tilt": 0, axis: delta}, "last": {axis: now}, "onset": None, "still": 0,
                            "unmeasured": False, "shift": [0.0, 0.0], "frames": 0, "unknown": 0,
                            "resolved": 0, "unresolved": 0}
        return self._output("step", label)

    def finish(self):
        """Reverse steps that would undo the excursion; informational until verified."""
        reverse = []
        for axis, (negative, positive) in (("pan", ("left", "right")), ("tilt", ("up", "down"))):
            count = self.ledger[axis]
            reverse += [negative if count > 0 else positive] * abs(count)
        return {"ledger": dict(self.ledger), "steps": self.steps, "reverse_steps": reverse,
                "locked": self.locked, "return_home": "blocked_unverified", "executable": False}

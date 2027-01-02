"""Animal-following control: closed-loop pan steps inside an owned observer session.

Off unless WILDLIFE_FOLLOW=1, and only with the inspected WS/client versions.
Pan only, by the camera's measured step (S340 built in; others via WILDLIFE_PAN_STEP). Every step is written to a durable ledger
before it is sent and verified by observed view motion afterwards; once the
target is lost the session returns by verified reverse steps before the stream
stops.

Fail closed in two levels:
- no_follow: no new forward steps (native person event, unexplained view motion
  at the start position). A verified return is still allowed.
- uncertain: position no longer known (failed verification, unexplained motion
  away from the start, send error). No more steps in this session, and no return.
  The start view is only ever relative, so the next session takes wherever the
  camera now points as its start; `ptz-ledger-clear` remains for manual recovery.
"""
import json
import os
import time
from pathlib import Path

from .core import log
from .ptz import StepPlanner, StepPolicy
from .supervised import VERIFIED_VERSIONS

PTZ_COMMAND = "device.pan_and_tilt"
PERSON_EVENTS = {"person detected", "stranger person detected"}


class Ledger:
    """Durable net pan/tilt offset from the start view, fsynced like the stream marker."""
    name = "ptz-ledger.json"

    def __init__(self, directory):
        self.path = Path(directory) / self.name

    def exists(self):
        return self.path.exists()

    def read(self):
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {"state": "unreadable"} if self.path.exists() else None

    def write(self, pan, state, tilt=0, **extra):
        temporary = self.path.with_suffix(".tmp")
        with temporary.open("w") as file:
            json.dump({"pan": pan, "tilt": tilt, "state": state, "updated": time.time(), **extra}, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, self.path)
        self._sync_dir()

    def clear(self):
        self.path.unlink(missing_ok=True)
        self._sync_dir()

    def _sync_dir(self):
        fd = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class Drift(Ledger):
    """Sum of the offsets that interrupted returns left behind, since the last confirmed home.

    An estimate for people to act on: an interrupted step may or may not have moved the camera, so
    nothing here ever turns the camera. 2026-12-06 the S340 stayed two steps left, unrecorded.
    """
    name = "ptz-drift.json"
    alert_steps = 2

    def add(self, ledger):
        total = self.total()
        for axis in ("pan", "tilt"):
            value = (ledger or {}).get(axis)
            total[axis] += value if isinstance(value, int) and not isinstance(value, bool) else 0
        total["interruptions"] += 1
        self.write(total["pan"], "estimate", tilt=total["tilt"], interruptions=total["interruptions"])
        return total

    def total(self):
        saved = self.read() or {}
        return {key: saved[key] if isinstance(saved.get(key), int) else 0 for key in ("pan", "tilt", "interruptions")}


# Measured pan content shift per step, normalized image width (ptz-probe, one camera each).
# A model missing here follows only once WILDLIFE_PAN_STEP gives its own measurement.
# S340: median of 91 verified steps in the 2026-10 to 2026-12 logs (p10-p90 0.127-0.158). The single
# probe of 2026-10-02 had given 0.118, and aiming for the middle needs the real size.
PAN_STEPS = {"T8170": .145, "SoloCam S340": .145}
# How long a commanded step may take to show up in the video. The S340 moves ~2 s after the command
# (p50 2.0 s over 62 steps). 2026-12-09 12:37 an E42 return step moved ~5 s after the command, after
# the 3.5 s default had already locked following as "step_motion_not_observed" (2 of 5 E42 steps).
MOTION_TIMEOUTS = {"T8173": 7.0, "SoloCam E42": 7.0}


# Seconds between two pan commands that the camera is known to carry out both (see StepPolicy.burst_spacing).
# The E42 was never measured and moves up to 5 s after a command: single steps only.
BURST_SPACINGS = {"T8170": .5, "SoloCam S340": .5}
# ...and between commands of a mixed pan/tilt chain (see StepPolicy.chain_spacing); needs a measured tilt step.
CHAIN_SPACINGS = {"T8170": .65, "SoloCam S340": .65}


def pan_step(config):
    """This camera's measured pan step, or None when it was never measured."""
    return config.pan_step or PAN_STEPS.get(config.device_model)


def follow_available(client, config):
    """Reason following cannot run in this session, or None."""
    if not config.follow:
        return "disabled"
    if pan_step(config) is None:
        return "pan_step_unmeasured"
    if any((client.version or {}).get(k) != v for k, v in VERIFIED_VERSIONS.items()):
        return "unverified_ws_versions"
    return None


class FollowController:
    def __init__(self, client, config, policy=None, since=None):
        """since: monotonic time from which a native person event counts (default: 5 s before now)."""
        self.client = client
        self.config = config
        # Closed loop; tilt only once its step and the steps to the upper limit were measured (ptz-probe --axis tilt).
        self.planner = StepPlanner(policy or StepPolicy(
            expected_step=pan_step(config) or StepPolicy.expected_step,
            motion_timeout=MOTION_TIMEOUTS.get(config.device_model, StepPolicy.motion_timeout),
            burst_spacing=BURST_SPACINGS.get(config.device_model, 0),
            chain_spacing=CHAIN_SPACINGS.get(config.device_model, 0),
            tilt_enabled=config.tilt_step > 0, tilt_expected_step=config.tilt_step, max_up_steps=config.tilt_up_steps,
            max_steps=config.max_steps, max_net_steps=config.max_net_steps))
        self.ledger = Ledger(config.data_dir)
        self.since = time.monotonic() - 5 if since is None else since
        self.no_follow = None
        self.uncertain = None
        self.steps_sent = 0
        self.return_verified = None
        self.last_step = None
        self.drift = Drift(config.data_dir)
        if self.ledger.exists():
            # A previous session lost the position. Waiting for the user cost four days of following
            # (2026-11-07 lock, a deer passed unfollowed on 11-11), so start from the current view instead.
            previous = self.ledger.read()
            total = self.drift.add(previous)
            log("follow_rezeroed", previous=previous, drift=total)
            if max(abs(total["pan"]), abs(total["tilt"])) >= Drift.alert_steps:
                log("view_drift_estimated", **total)
            self.ledger.clear()
        client.extra_commands = frozenset({PTZ_COMMAND})

    @property
    def offset(self):
        return self.planner.ledger["pan"]

    @property
    def tilt(self):
        return self.planner.ledger["tilt"]

    @property
    def moved(self):
        return self.offset != 0 or self.tilt != 0

    def _write(self, state):
        self.ledger.write(self.offset, state, tilt=self.tilt)

    def close(self):
        self.client.extra_commands = frozenset()

    def fail(self, reason):
        """The caller could not finish verification (e.g. return deadline): position unknown."""
        self._mark_uncertain(reason)
        self.return_verified = False

    def _mark_uncertain(self, reason):
        if not self.uncertain:
            self.uncertain = reason
            if self.moved or self.planner.pending is not None:
                self._write("uncertain")
            log("follow_locked", level="uncertain", reason=reason, offset=self.offset, tilt=self.tilt)

    def _stop_following(self, reason):
        if not self.no_follow:
            self.no_follow = reason
            log("follow_locked", level="no_follow", reason=reason, offset=self.offset)

    def _guard(self, camera):
        if any(name in PERSON_EVENTS and at >= self.since for at, name in self.client.device_events):
            self._stop_following("person_present_native_tracking")
        if self._foreign_motion(camera):
            # Not our step: native tracking or wind moved the view.
            if self.moved:
                self._mark_uncertain("unexplained_view_motion_away_from_start")
            else:
                self._stop_following("unexplained_view_motion")

    def _foreign_motion(self, camera):
        """Whether the view moved, or may have moved, without a step of ours."""
        camera = camera or {}
        if self.planner.pending is not None:
            return False
        if camera.get("moving") or camera.get("missed"):
            return True
        if camera.get("jump"):
            # The picture changed at once (infrared, exposure). Without a match between the views before
            # and after it, only a view at the start can go on: there is no way back to lose.
            log("scene_change", gap=camera.get("gap"), offset=self.offset, tilt=self.tilt)
            return camera.get("gap") == "unresolved" and self.moved
        return False

    async def _drive(self, decision, now, camera, returning):
        was_pending = self.planner.pending is not None
        plan = self.planner.plan(decision, now, camera, returning=returning)
        if self.planner.measured:
            self.last_step = {"returning": returning, "verified": not self.planner.locked, **self.planner.measured}
            log("follow_step_measured", **self.last_step)
            self.planner.measured = None
        if self.planner.locked:
            self._mark_uncertain(self.planner.locked)
            return plan
        if was_pending and self.planner.pending is None and not plan["command"]:
            # Verified (or, for UP at the mechanical limit, provably not moved and not counted).
            if self.moved:
                self._write("known")
            else:
                self.ledger.clear()
        if plan["command"]:
            # Ledger first: a crash after sending must never look like the start position.
            self._write("pending")
            try:
                await self.client.command(PTZ_COMMAND, serialNumber=self.config.serial,
                                          direction=plan["command"]["direction"])
            except Exception as error:
                # Rejected, timed out or disconnected: whether the camera moved is unknown.
                self._mark_uncertain(f"send_failed:{type(error).__name__}")
                return plan
            self.steps_sent += 1
            if self.planner.pending:
                # The camera has its time to move from the acknowledgement, not from before the send.
                self.planner.pending["sent"] = time.monotonic()
            log("follow_step", label=plan["command"]["label"], offset=self.offset, tilt=self.tilt, returning=returning,
                second=plan["reason"] == "second_step")
        return plan

    async def act(self, decision, now, camera):
        """Forward following for one frame."""
        if self.uncertain:
            return None
        self._guard(camera)
        if self.uncertain:
            return None
        if self.no_follow:
            decision = {"action": "none"}  # Still verify any pending step.
            self.planner.cancel_second()
        return await self._drive(decision, now, camera, returning=False)

    def returning_needed(self):
        return not self.uncertain and (self.moved or self.planner.pending is not None)

    async def return_step(self, now, camera):
        """Feed one frame while returning; True once home is verified or return is impossible."""
        if self.uncertain:
            self.return_verified = False
            return True
        if not self.moved and self.planner.pending is None:
            self.ledger.clear()
            self.return_verified = True
            return True
        if self._foreign_motion(camera):
            self._mark_uncertain("unexplained_view_motion_during_return")
            self.return_verified = False
            return True
        # Pan back first, then tilt (UP is the negative tilt direction, so a negative ledger returns DOWN).
        horizontal = "left" if self.offset > 0 else "right" if self.offset < 0 else "center"
        vertical = "center" if horizontal != "center" else "down" if self.tilt < 0 else "up" if self.tilt > 0 else "center"
        await self._drive({"action": "move", "horizontal": horizontal, "vertical": vertical}, now, camera, returning=True)
        if self.uncertain:
            self.return_verified = False
            return True
        if not self.moved and self.planner.pending is None:
            self.ledger.clear()
            self.return_verified = True
            return True
        return False

    def return_seconds(self):
        p = self.planner.policy
        return (abs(self.offset) + abs(self.tilt) + 1) * (p.motion_timeout + p.settle_timeout) + 2

    def summary(self):
        """Session report; `ledger_present` true means the next session restarts from the current view."""
        return {"enabled": True, "steps_sent": self.steps_sent, "offset": self.offset, "tilt_offset": self.tilt,
                "up_limit_reached": self.planner.up_limit,
                "no_follow": self.no_follow, "uncertain": self.uncertain,
                "return_verified": self.return_verified, "ledger_present": self.ledger.exists(),
                "last_step": self.last_step, "drift_estimate": self.drift.total()}


async def ledger_clear(config, confirm=None):
    """Supervised: clear a left-over ledger only after the user confirms in the owner App that the camera is home."""
    from .probe import stdin_confirm
    ledger, drift = Ledger(config.data_dir), Drift(config.data_dir)
    state = ledger.read() or drift.read()
    log("READY", mode="ptz-ledger-clear", ledger=state,
        awaiting="user_confirms_camera_at_home_in_app_then_stdin_HOME")
    if state is None:
        log("ledger_absent")
        return False
    if not await (confirm or stdin_confirm)("HOME", None):
        log("ledger_kept", ledger=state)
        return False
    ledger.clear()
    drift.clear()
    log("ledger_cleared", previous=state)
    return True

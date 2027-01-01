"""Temporal animal-following policy. Produces proposals only, never device I/O."""
import math
from dataclasses import dataclass

from .motion import MOTION_LABEL
from .vision import ANIMAL_LABELS


@dataclass(frozen=True)
class TrackingPolicy:
    # Recorded S340 clips (deer day/night, coyote) show stable boxes but labels flipping among
    # dog/cat/squirrel/deer with scores 0.1–0.6, so association ignores species and uses
    # hysteresis: start ≥0.3, continue ≥0.12, and no move until the track has scored ≥0.4.
    acquire_confidence: float = .3
    continue_confidence: float = .12
    move_confidence: float = .4
    duplicate_distance: float = .03   # boxes this close are one object with several labels
    confirm_frames: int = 3
    resume_frames: int = 2
    association_distance: float = .22
    ambiguity_margin: float = .04
    maximum_area_ratio: float = 3
    smoothing: float = .5
    # The goal is the animal in the middle of the picture. This is only the smallest offset worth reporting;
    # whether a step of this camera would bring the animal closer to the middle is the planner's question.
    centre_tolerance: float = .06
    proposal_interval: float = .3  # every frame: the planner verifies a step before the next one anyway
    loss_seconds: float = 2
    # After the view moves, frames this long are not held against a track's persistence:
    # blurred, and MotionBlobs is still relearning the background (settle_frames at 3 fps ≈ 1 s).
    view_settle_seconds: float = 1.5
    maximum_unseen_seconds: float = 4  # a view that keeps moving cannot hold a track forever
    maximum_frame_gap: float = 1
    maximum_result_age: float = 1.5
    maximum_camera_shift: float = .3
    # Movement-only evidence (motion.MotionBlobs) may turn the camera only once the track has
    # matched this many frames and actually travelled; a swaying bush flickers in place.
    motion_confirm_frames: int = 5
    minimum_travel: float = .04
    # ...and was matched in most frames since it appeared. 2026-10-15 03:50: in heavy rain an
    # intermittent noise track (≈5 of 13 frames) triggered a step; real animals match nearly every frame.
    motion_persistence: float = .7
    motion_merge_distance: float = .05
    motion_area_ratio: float = 6
    # Whether a track the model never scored ≥ move_confidence may turn the camera on movement alone.
    # Off since MegaDetector: on 14 recorded clips all 15 such moves chased insects or rain near the
    # lens (2026-11-03/04 nights) and none was an animal; identity kept through pans was unchanged (22/34).
    motion_only_moves: bool = False
    # Whether a model track must also have travelled minimum_travel (scene coordinates, so our own
    # pans do not count) before the first step. 2026-11-30 E42 nights: 39 first steps went to boxes
    # that never moved (≤0.005 over minutes) at four fixed spots, scored "animal" up to 0.72 under IR;
    # on all recorded S340 follows the animal travelled ≥0.15 within the session.
    require_travel: bool = True
    # ...unless the model is this sure. 2026-12-10 15:57 a deer grazing still at the frame edge (0.97)
    # waited 21 s for travel; the fixed IR objects behind require_travel peaked at 0.72.
    still_move_confidence: float = .85
    # In daylight less will do: the fixed objects above were all seen under infrared. 2027-01-01 10:27 a
    # deer stood 0.29 right of the middle for two minutes (at most 0.80) and the camera never turned; the
    # best daytime score of a box that stayed in one place without being an animal was 0.57.
    still_move_confidence_daylight: float = .7
    # Aim where a walking animal will be when the step shows, not where it is. A step becomes visible
    # 2.0 s (p50) after the command, and one more frame or two passes before the next can be sent.
    # 2026-12-29 03:46 a deer walked out at 0.04 widths/s and the first pan went out 3 s late.
    lead_seconds: float = 2.5
    velocity_window: float = 1.5     # seconds of positions behind a speed estimate
    velocity_frames: int = 4         # ...and at least this many of them
    minimum_speed: float = .02       # widths/s; below this the box is only jittering
    speed_agreement: float = .8      # share of position pairs that must move the same way
    maximum_lead: float = .2         # furthest a prediction may be from the seen position
    # Before its speed is known the animal is not aimed at, for at most this long. 2026-12-31 both S340
    # sessions began with a step the wrong way, sent one frame before the speed showed a deer walking in.
    speed_wait_seconds: float = 1.5
    # Several animals. Those that fit in one picture are followed as a group, by its middle; where the
    # target is one of two boxes close together it no longer matters which one. 2027-01-01 10:27 a herd
    # held the camera back for 23 of 127 s because of exactly that question.
    group_span: float = .5           # furthest apart (each axis) the animals of one group may be...
    group_leave_span: float = .6     # ...and how far before one that belongs to it is left behind
    companion_distance: float = .12  # furthest another animal's box may jump between two frames
    companion_seconds: float = 1     # unseen for longer, it no longer counts
    group_smoothing: float = .3      # a box that flickers must not swing the middle of the group

    def __post_init__(self):
        flags = ("motion_only_moves", "require_travel")
        values = {k: v for k, v in vars(self).items() if k not in flags}
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in values.values()):
            raise ValueError("Tracking policy values must be positive and finite")
        if not all(isinstance(getattr(self, k), bool) for k in flags):
            raise ValueError("motion_only_moves and require_travel must be boolean")
        if (not isinstance(self.confirm_frames, int) or not isinstance(self.resume_frames, int)
                or not isinstance(self.motion_confirm_frames, int) or self.motion_confirm_frames < self.confirm_frames
                or not isinstance(self.velocity_frames, int) or self.velocity_frames < 3
                or self.speed_agreement > 1 or self.maximum_lead >= .5
                or self.minimum_travel >= .5 or self.motion_area_ratio < self.maximum_area_ratio
                or self.motion_persistence > 1
                or self.confirm_frames < 2 or self.resume_frames < 2
                or self.centre_tolerance >= .5
                or not self.continue_confidence <= self.acquire_confidence <= self.move_confidence
                <= self.still_move_confidence_daylight <= self.still_move_confidence <= 1
                or self.duplicate_distance >= self.ambiguity_margin
                or self.smoothing > 1 or self.maximum_area_ratio < 1
                or self.maximum_camera_shift >= 1
                or self.maximum_unseen_seconds < self.loss_seconds
                or self.ambiguity_margin >= self.association_distance
                or not self.association_distance < self.group_span <= self.group_leave_span < 1
                or self.group_smoothing > 1):
            raise ValueError("Invalid conservative tracking policy")


def _same_object(item, kept, duplicate_distance, motion_distance):
    distance = math.dist(item["center"], kept["center"])
    motion = (item["label"] == MOTION_LABEL, kept["label"] == MOTION_LABEL)
    if all(motion):
        return distance <= motion_distance  # fragments of one moving body
    if any(motion):
        # A moving blob inside a model box is the same animal; their centroids differ.
        model_area = kept["area"] if motion[0] else item["area"]
        return distance <= max(duplicate_distance, .5 * math.sqrt(model_area), motion_distance)
    ratio = item["area"] / kept["area"]
    return distance <= duplicate_distance and .67 <= ratio <= 1.5


def candidates(detections, threshold, duplicate_distance=.03, motion_distance=.05):
    """Valid animal boxes and moving blobs ≥ threshold, with same-object duplicates merged.

    A merged candidate keeps the highest score and records every label's best score,
    so species can be voted over the track instead of trusted per frame. `model_score`
    is the best score from the model itself (0 for movement-only evidence).
    """
    valid = []
    for item in detections:
        try:
            label, score, area = item["label"], item["score"], item["area"]
            x, y = item["center"]
            if label not in ANIMAL_LABELS and label != MOTION_LABEL:
                continue
            if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in (score, area, x, y)):
                continue
            if not (threshold <= score <= 1 and 0 < area <= 1 and 0 <= x <= 1 and 0 <= y <= 1):
                continue
            valid.append({"label": label, "score": score, "area": area, "center": (x, y)})
        except (KeyError, TypeError, ValueError):
            continue
    merged = []
    for item in sorted(valid, key=lambda d: (-d["score"], d["label"], d["center"])):
        model_score = 0 if item["label"] == MOTION_LABEL else item["score"]
        for kept in merged:
            if _same_object(item, kept, duplicate_distance, motion_distance):
                kept["votes"][item["label"]] = max(kept["votes"].get(item["label"], 0), item["score"])
                kept["model_score"] = max(kept["model_score"], model_score)
                break
        else:
            merged.append({**item, "votes": {item["label"]: item["score"]}, "model_score": model_score})
    return sorted(merged, key=lambda d: (-d["score"] * d["area"], d["label"], d["center"]))


class AnimalTracker:
    """Conservative single-target geometry, not identity recognition or PTZ control.

    One animal is the target; others near it only move the point that is aimed at, to the
    middle of the group. No return command, duration, angle, serial or camera connection
    exists in this policy.
    A measured whole-frame shift (motion.CameraMotion) moves the stored target
    with the view, so camera motion from any controller does not break the
    association; while the view is moving, no new move is proposed.
    """
    def __init__(self, policy=None):
        self.policy = policy or TrackingPolicy()
        self.target = None
        self.others = []  # further animals in view: each {"center", "origin", "best", "matched", "last_seen", "real", "joined"}
        self.sequence = 0
        self.last_update = None
        self.last_move = -math.inf
        self.last_direction = (0, 0)
        self.hits = 0
        self.confirmed = False
        self.held = False
        self.view_moved_at = -math.inf

    def _output(self, state, reason, action="none", direction=(0, 0)):
        target = self.target
        # Species is a score-weighted vote over the whole track, and stays tentative.
        label = None
        if target:
            named = {k: v for k, v in target["tally"].items() if k != MOTION_LABEL} or target["tally"]
            label = max(named, key=lambda k: (named[k], k))
        return {"state": state, "reason": reason, "action": action,
                "target_id": target["id"] if target else None,
                "label": label,
                # Smoothed position in the current view (0–1), logged for where-animals-go statistics.
                "center": [round(v, 3) for v in target["center"]] if target else None,
                # Both [sideways, down]: picture widths/heights per second, and the predicted offset from the middle.
                "speed": [round(v, 3) for v in target["speed"]] if target else None,
                "aim": [round(v, 3) for v in target["aim"]] if target else None,
                "group": target["group"] if target else None,  # animals aimed at together, 1 = the target alone
                "horizontal": {-1: "left", 0: "center", 1: "right"}[direction[0]],
                "vertical": {-1: "up", 0: "center", 1: "down"}[direction[1]],
                "control_enabled": False, "return_home": "blocked_unverified"}

    def _stop(self, state, reason):
        action = "stop" if self.last_direction != (0, 0) else "none"
        self.last_direction = (0, 0)
        return self._output(state, reason, action)

    def _hold(self, reason):
        self.hits = 0
        self.held = True
        return self._stop("HOLD", reason)

    def _speed(self, axis):
        """Speed in the scene along one axis (picture sizes/s), 0 when jitter or a single jump of the box.

        Median of the slopes between all pairs of positions: one box on the wrong animal cannot set it.
        """
        p, track = self.policy, [(t, place[axis]) for t, place in self.target["track"]]
        if len(track) < p.velocity_frames:
            return 0.0
        slopes = sorted((x2 - x1) / (t2 - t1) for i, (t1, x1) in enumerate(track) for t2, x2 in track[i + 1:])
        speed = min(slopes[(len(slopes) - 1) // 2], slopes[len(slopes) // 2], key=abs)
        agree = sum(v * speed > 0 for v in slopes) / len(slopes)
        return speed if abs(speed) >= p.minimum_speed and agree >= p.speed_agreement else 0.0

    def _aim(self, now):
        """Predict the offset from the middle when a step sent now shows; returns its direction."""
        p, target = self.policy, self.target
        speed, aim, direction = [], [], []
        for axis in (0, 1):
            v = self._speed(axis)
            # A walking animal is ahead of its smoothed position: take the line through the recent boxes.
            places = sorted(place[axis] + v * (now - t) for t, place in target["track"]) if v else ()
            place = (places[(len(places) - 1) // 2] + places[len(places) // 2]) / 2 if v else target["center"][axis]
            offset = place + target["to_middle"][axis] + max(-p.maximum_lead, min(p.maximum_lead, v * p.lead_seconds)) - .5
            speed.append(v)
            aim.append(offset)
            direction.append((offset > p.centre_tolerance) - (offset < -p.centre_tolerance))
        target["speed"], target["aim"] = tuple(speed), tuple(aim)
        return tuple(direction)

    def _sure(self, camera):
        """Score from which an animal that stands still is believed."""
        daylight = (camera or {}).get("grayscale") is False  # unknown counts as infrared
        return self.policy.still_move_confidence_daylight if daylight else self.policy.still_move_confidence

    def _watch_others(self, boxes, observed_at, sure):
        """Keep count of the other animals, by the rules the target itself has to meet before a step."""
        p = self.policy
        self.others = [o for o in self.others if observed_at - o["last_seen"] < p.loss_seconds]
        pairs = sorted(((math.dist(o["center"], box["center"]), i, j) for i, o in enumerate(self.others)
                        for j, box in enumerate(boxes)), key=lambda pair: pair[0])
        known, used = set(), set()
        for distance, i, j in pairs:
            if distance > p.companion_distance or i in known or j in used:
                continue
            known.add(i)
            used.add(j)
            other, box = self.others[i], boxes[j]
            if distance > p.duplicate_distance:  # rather another box than a walk: not evidence of movement
                other["origin"] = box["center"]
            other.update(center=box["center"], best=max(other["best"], box["model_score"]),
                         matched=other["matched"] + 1, last_seen=observed_at)
            other["real"] = other["real"] or (other["matched"] >= p.confirm_frames and other["best"] >= p.move_confidence and (
                not p.require_travel or other["best"] >= sure or math.dist(other["origin"], other["center"]) >= p.minimum_travel))
        self.others += [{"center": box["center"], "origin": box["center"], "best": box["model_score"], "matched": 1,
                         "last_seen": observed_at, "real": False, "joined": False}
                        for j, box in enumerate(boxes) if j not in used and box["model_score"] >= p.acquire_confidence]

    def _gather(self, observed_at):
        """Point the aim at the middle of the animals that fit in one picture with the target."""
        p, target = self.policy, self.target
        here = target["raw_center"]
        low, high, count = list(here), list(here), 1
        for other in sorted(self.others, key=lambda o: (not o["joined"], math.dist(o["center"], here))):
            wide = [max(h, c) - min(l, c) for l, h, c in zip(low, high, other["center"])]
            other["joined"] = (other["real"] and observed_at - other["last_seen"] <= p.companion_seconds
                               and max(wide) <= (p.group_leave_span if other["joined"] else p.group_span))
            if other["joined"]:
                low = [min(l, c) for l, c in zip(low, other["center"])]
                high = [max(h, c) for h, c in zip(high, other["center"])]
                count += 1
        a = p.group_smoothing
        target["to_middle"] = tuple(a * ((l + h) / 2 - c) + (1 - a) * old
                                    for l, h, c, old in zip(low, high, here, target["to_middle"]))
        target["group"] = count

    def update(self, detections, now, observed_at=None, camera=None):
        if (not math.isfinite(now) or (self.last_update is not None and now < self.last_update)):
            raise ValueError("Tracking requires finite monotonic timestamps")
        observed_at = now if observed_at is None else observed_at
        if not math.isfinite(observed_at) or observed_at > now:
            raise ValueError("Observation timestamp must be finite and not in the future")
        gap = self.last_update is not None and now - self.last_update > self.policy.maximum_frame_gap
        self.last_update = now
        if (camera or {}).get("moving"):
            self.view_moved_at = observed_at
        # While the view moves the animal is blurred, and movement evidence must relearn the
        # background afterwards (motion.MotionBlobs), so the loss clock restarts when the view
        # stops. Recorded 2026-10-30 deer pans: the blob returned 1–1.7 s after the motion.
        unseen_since = max(self.target["last_seen"], self.view_moved_at) if self.target else None
        if self.target and (now - unseen_since >= self.policy.loss_seconds
                            or now - self.target["last_seen"] >= self.policy.maximum_unseen_seconds):
            lost = self._stop("LOST", "target_timeout")
            self.target, self.others = None, []
            self.hits = 0
            self.confirmed = self.held = False
            return lost  # Do not switch to a different animal in the same update.
        if self.target and observed_at - self.view_moved_at >= self.policy.view_settle_seconds:
            self.target["updates"] += 1  # every observable frame since acquisition, matched or not
        shift = (camera or {}).get("shift")
        if self.target and shift is not None:
            if max(abs(shift[0]), abs(shift[1])) > self.policy.maximum_camera_shift:
                return self._hold("camera_shift_too_large")
            # Content moved with the view; keep the stored track in image coordinates.
            for key in ("center", "raw_center", "origin"):
                self.target[key] = tuple(v + d for v, d in zip(self.target[key], shift))
            self.target["track"] = [(t, (x + shift[0], y + shift[1])) for t, (x, y) in self.target["track"]]
            for other in self.others:
                for key in ("center", "origin"):
                    other[key] = tuple(v + d for v, d in zip(other[key], shift))
        elif self.target and camera is not None:
            self.target["track"] = []  # the view may have moved: earlier positions no longer compare
        if now - observed_at > self.policy.maximum_result_age:
            return self._hold("stale_result") if self.target else self._output("EMPTY", "stale_result")
        if self.target and observed_at <= self.target["last_seen"]:
            return self._hold("repeated_or_old_frame")
        if gap and self.target:
            return self._hold("frame_gap")
        p = self.policy
        threshold = p.continue_confidence if self.target else p.acquire_confidence
        available = candidates(detections, threshold, p.duplicate_distance, p.motion_merge_distance)
        if not self.target:
            if not available:
                return self._output("EMPTY", "no_qualified_animal")
            chosen = available[0]
            self.sequence += 1
            self.target = {**chosen, "id": self.sequence, "last_seen": observed_at,
                           "raw_center": chosen["center"], "origin": chosen["center"],
                           "model_best": chosen["model_score"], "matched": 1, "updates": 1,
                           "tally": dict(chosen["votes"]), "track": [(observed_at, tuple(chosen["center"]))],
                           "speed": (0.0, 0.0), "aim": (0.0, 0.0), "blind_since": observed_at,
                           "to_middle": (0.0, 0.0), "group": 1,
                           "areas": {"motion" if chosen["label"] == MOTION_LABEL else "model": chosen["area"]}}
            self.hits, self.confirmed, self.held = 1, False, False
            self.others = []
            self._watch_others([c for c in available[1:] if c["label"] != MOTION_LABEL], observed_at, self._sure(camera))
            return self._output("ACQUIRING", "confirming_target")

        matches = []
        for candidate in available:
            # Species labels flip on real footage; association is geometric only.
            distance = math.dist(candidate["center"], self.target["raw_center"])
            # Sizes compare only like with like: a moving blob covers part of the body, so its area
            # says nothing about a model box (recorded 2026-10-30: a deer tracked as a blob was then
            # boxed as "dog" 10× larger and rejected every other frame). Blobs fragment; more slack.
            kind = "motion" if candidate["label"] == MOTION_LABEL else "model"
            reference = self.target["areas"].get(kind)
            bound = p.motion_area_ratio if kind == "motion" else p.maximum_area_ratio
            sized = reference is None or 1 / bound <= candidate["area"] / reference <= bound
            if distance <= p.association_distance and sized:
                matches.append((distance, candidate))
        matches.sort(key=lambda pair: pair[0])
        if not matches:
            return self._hold("target_not_matched")
        # Two boxes about equally near: either will do, since both are part of what is aimed at.
        close = [pair for pair in matches if pair[0] - matches[0][0] <= p.ambiguity_margin]
        distance, chosen = next((pair for pair in close if pair[1]["label"] != MOTION_LABEL), close[0])
        if len(close) > 1 and distance > p.duplicate_distance:
            # Perhaps the other animal. Carry everything over to it, so that the change is neither a walk
            # nor a speed, and the point aimed at stays where it was.
            change = tuple(a - b for a, b in zip(chosen["center"], self.target["raw_center"]))
            walked = math.dist(self.target["origin"], self.target["raw_center"]) >= p.minimum_travel
            for key in ("center", "raw_center", "origin"):
                self.target[key] = tuple(v + d for v, d in zip(self.target[key], change))
            if not walked:  # boxes that merge and split again must not add up to a walk
                self.target["origin"] = chosen["center"]
            self.target["track"] = [(t, (x + change[0], y + change[1])) for t, (x, y) in self.target["track"]]
            self.target["to_middle"] = tuple(v - d for v, d in zip(self.target["to_middle"], change))
        self._watch_others([c for c in available if c is not chosen and c["label"] != MOTION_LABEL], observed_at, self._sure(camera))
        alpha = self.policy.smoothing
        center = tuple(alpha * v + (1 - alpha) * old for v, old in zip(chosen["center"], self.target["center"]))
        tally = self.target["tally"]
        for label, score in chosen["votes"].items():
            tally[label] = tally.get(label, 0) + score
        self.target.update({k: chosen[k] for k in ("label", "score", "area")}, center=center,
                           raw_center=chosen["center"], last_seen=observed_at,
                           model_best=max(self.target["model_best"], chosen["model_score"]),
                           matched=self.target["matched"] + 1)
        self.target["areas"]["motion" if chosen["label"] == MOTION_LABEL else "model"] = chosen["area"]
        self.target["track"] = [(t, place) for t, place in self.target["track"] if observed_at - t <= p.velocity_window]
        if chosen["label"] != MOTION_LABEL:  # a blob covers a changing part of the body
            self.target["track"].append((observed_at, tuple(chosen["center"])))
        if len(self.target["track"]) >= p.velocity_frames:
            self.target["blind_since"] = None
        elif self.target["blind_since"] is None:
            self.target["blind_since"] = observed_at
        self._gather(observed_at)
        self.hits += 1
        needed = self.policy.resume_frames if self.confirmed else self.policy.confirm_frames
        if self.hits < needed:
            return self._output("HOLD" if self.held else "ACQUIRING", "confirming_target")
        self.confirmed, self.held = True, False
        if (camera or {}).get("moving"):
            return self._stop("TRACKING", "camera_moving")
        travelled = math.dist(self.target["origin"], self.target["raw_center"])
        persistent = self.target["matched"] / self.target["updates"] >= p.motion_persistence
        moving_animal = (p.motion_only_moves and self.target["matched"] >= p.motion_confirm_frames
                         and travelled >= p.minimum_travel and persistent)
        if self.target["model_best"] < p.move_confidence and not moving_animal:
            # Neither a confident model detection nor a persistent, travelling moving region yet.
            return self._output("TRACKING", "awaiting_confident_detection")
        if p.require_travel and travelled < p.minimum_travel and self.target["model_best"] < self._sure(camera):
            # A confident box that has never moved (in scene coordinates) is not worth a step yet.
            return self._output("TRACKING", "awaiting_travel")
        if self.target["blind_since"] is not None and observed_at - self.target["blind_since"] < p.speed_wait_seconds:
            return self._stop("TRACKING", "measuring_speed")
        direction = self._aim(now)
        if direction == (0, 0):
            return self._stop("TRACKING", "centred")
        if now - self.last_move < self.policy.proposal_interval:
            return self._output("TRACKING", "rate_limited")
        self.last_move, self.last_direction = now, direction
        return self._output("TRACKING", "target_off_center", "move", direction)

    def finish(self):
        result = self._stop("ENDED", "session_ended")
        self.target, self.others = None, []
        self.hits = 0
        self.confirmed = self.held = False
        return result

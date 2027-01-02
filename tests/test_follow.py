"""Follow-path preparation: synthetic motion, planning bounds and trigger context.

None of these tests move a camera or measure real step size, direction or
animal recall. They pin behavior that a later supervised hardware stage needs.
"""
import asyncio
import json
import random
import subprocess
import unittest
from unittest.mock import AsyncMock, patch

import test_observer as fixtures
from wildlife_tracker.core import trigger_context
from wildlife_tracker.ptz import AXIS, DIRECTIONS, StepPlanner, StepPolicy
from wildlife_tracker.tracking import AnimalTracker, TrackingPolicy
from wildlife_tracker.supervised import pilot
from wildlife_tracker.vision import FRAME_BYTES, HEIGHT, WIDTH

STILL = {"shift": (0.0, 0.0), "response": .9, "moving": False}
OPEN = StepPolicy(closed_loop=False)


def animal(x=.8, y=.5, label="deer", score=.8, area=.1):
    return {"label": label, "score": score, "area": area, "center": [x, y]}


def move(horizontal="right", vertical="center"):
    return {"action": "move", "horizontal": horizontal, "vertical": vertical}


class CameraMotionTests(unittest.TestCase):
    def frames(self, shift):
        import cv2
        import numpy as np
        rng = np.random.default_rng(3)
        scene = cv2.GaussianBlur((rng.random((HEIGHT + 40, WIDTH + 80, 3)) * 255).astype(np.uint8), (0, 0), 1)
        first = np.ascontiguousarray(scene[20:20 + HEIGHT, 40:40 + WIDTH])
        # View turned right by `shift` pixels: content moves left in the image.
        second = np.ascontiguousarray(scene[20:20 + HEIGHT, 40 + shift:40 + shift + WIDTH])
        return first.tobytes(), second.tobytes()

    def estimate(self, first, second):
        from wildlife_tracker.motion import CameraMotion, prepare
        motion = CameraMotion()
        self.assertIsNone(motion.update(prepare(first, WIDTH, HEIGHT))["moving"])
        return motion.update(prepare(second, WIDTH, HEIGHT))

    def test_pan_reports_content_shift_sign_and_moving(self):
        result = self.estimate(*self.frames(32))
        self.assertTrue(result["moving"])
        self.assertAlmostEqual(result["shift"][0], -32 / WIDTH, delta=.006)
        self.assertAlmostEqual(result["shift"][1], 0, delta=.006)

    def test_still_view_is_known_still(self):
        first, _ = self.frames(0)
        result = self.estimate(first, first)
        self.assertIs(result["moving"], False)

    def test_textureless_view_is_unknown_not_still(self):
        blank = bytes(FRAME_BYTES)
        result = self.estimate(blank, blank)
        self.assertIsNone(result["shift"])
        self.assertIsNone(result["moving"])


class MotionGapTests(unittest.TestCase):
    """An unmeasurable frame during a turn: 8 of 9 lost E42 follows, 2026-12-12 to 12-18."""
    def view(self, x=0, y=0, seed=3):
        import cv2
        import numpy as np
        from wildlife_tracker.motion import prepare
        rng = np.random.default_rng(seed)
        scene = cv2.GaussianBlur((rng.random((HEIGHT + 400, WIDTH + 400, 3)) * 255).astype(np.uint8), (0, 0), 6)
        scene = cv2.normalize(scene, None, 0, 255, cv2.NORM_MINMAX)
        return prepare(np.ascontiguousarray(scene[200 + y:200 + y + HEIGHT, 200 + x:200 + x + WIDTH]).tobytes(),
                       WIDTH, HEIGHT)

    def run_views(self, *views):
        from wildlife_tracker.motion import CameraMotion
        motion = CameraMotion()
        return [motion.update(v) for v in views]

    def test_direct_shift_covers_whole_steps_on_both_axes(self):
        from wildlife_tracker.motion import view_shift
        home = self.view()
        for x, y in ((98, 0), (-98, 0), (0, 40), (0, -90), (0, 0)):
            dx, dy = view_shift(home, self.view(x, y))
            self.assertAlmostEqual(dx, -x / WIDTH, delta=.013)
            self.assertAlmostEqual(dy, -y / HEIGHT, delta=.02)

    def test_different_scenes_do_not_match(self):
        from wildlife_tracker.motion import view_shift
        self.assertIsNone(view_shift(self.view(), self.view(seed=8)))

    def test_turn_hidden_by_an_unknown_frame_is_recovered(self):
        import numpy as np
        home, partway, turned = self.view(), self.view(20), self.view(98)
        blank = np.zeros_like(home)
        results = self.run_views(home, home, partway, blank, turned, turned, turned)
        self.assertIsNone(results[3]["moving"])
        found = [r for r in results if r["gap"]]
        self.assertEqual([r["gap"] for r in found], ["resolved"])
        self.assertIs(found[0]["moving"], False)
        self.assertAlmostEqual(sum(r["shift"][0] for r in results if r["shift"]), -98 / WIDTH, delta=.013)

    def test_measuring_does_not_change_the_views(self):
        # OpenCV windows its inputs in place at this size; each view was then compared half erased.
        home, turned = self.view(), self.view(40)
        copies = home.copy(), turned.copy()
        self.run_views(home, turned, home)
        self.assertTrue((home == copies[0]).all() and (turned == copies[1]).all())

    def test_still_view_around_an_unknown_frame_missed_nothing(self):
        import numpy as np
        home = self.view()
        last = self.run_views(home, home, np.zeros_like(home), home, home)
        found = [r for r in last if r["gap"]]
        self.assertEqual([(r["gap"], r["missed"]) for r in found], [("resolved", None)])

    def test_an_impossibly_large_single_shift_is_unknown_not_a_turn(self):
        # E42 2026-12-12 01:17: one frame of (-0.405, -0.284), then a still view.
        from unittest.mock import patch
        import cv2
        home = self.view()
        peaks = iter([((0.0, 0.0), .9), ((-64.8, -25.6), .435), ((0.0, 0.0), .8)])
        with patch.object(cv2, "phaseCorrelate", lambda *a: next(peaks)):
            results = self.run_views(home, home, home, home)
        self.assertIsNone(results[2]["moving"])
        self.assertEqual((results[3]["gap"], results[3]["jump"], results[3]["missed"]), ("resolved", True, None))


class PlannerGapTests(unittest.TestCase):
    UNKNOWN = {"shift": None, "response": .05, "moving": None, "gap": None, "missed": None}

    def recovered(self, shift, missed):
        return {"shift": shift, "response": .8, "moving": False, "gap": "resolved", "missed": missed}

    def planner(self):
        planner = StepPlanner(StepPolicy(expected_step=.154, motion_timeout=7))
        self.assertEqual(planner.plan(move("left"), 0, STILL)["reason"], "step")
        return planner

    def test_step_with_an_unmeasured_frame_verifies(self):
        # E42 2026-12-16 07:31: 0.028 seen, one unknown frame, then still; locked as step_shift_mismatch.
        planner = self.planner()
        planner.plan(move("left"), 2.3, {"shift": (.028, .002), "moving": True})
        planner.plan(move("left"), 2.5, self.UNKNOWN)
        planner.plan(move("left"), 2.6, self.recovered((.12, 0.0), (.12, 0.0)))
        self.assertEqual(planner.plan({"action": "none"}, 2.9, STILL)["reason"], "no_move_proposal")
        self.assertIsNone(planner.locked)
        self.assertAlmostEqual(planner.measured["along"], .148, places=3)

    def test_step_hidden_entirely_by_unknown_frames_verifies(self):
        # E42 2026-12-16 16:56: nothing but one unknown frame; locked as step_motion_not_observed.
        planner = self.planner()
        planner.plan(move("left"), 2.5, self.UNKNOWN)
        planner.plan(move("left"), 2.7, self.recovered((.15, 0.0), (.15, 0.0)))
        planner.plan({"action": "none"}, 3, STILL)
        self.assertIsNone(planner.locked)
        self.assertIsNone(planner.pending)

    def test_recovered_shift_in_the_wrong_direction_still_locks(self):
        planner = self.planner()
        planner.plan(move("left"), 2.5, self.UNKNOWN)
        planner.plan(move("left"), 2.7, self.recovered((-.15, 0.0), (-.15, 0.0)))
        planner.plan({"action": "none"}, 3, STILL)
        self.assertEqual(planner.locked, "step_shift_mismatch")

    def test_unresolved_gap_still_locks(self):
        planner = self.planner()
        planner.plan(move("left"), 2.3, {"shift": (.028, .002), "moving": True})
        planner.plan(move("left"), 2.5, self.UNKNOWN)
        planner.plan(move("left"), 2.6, {**STILL, "gap": "unresolved", "missed": None})
        planner.plan({"action": "none"}, 2.9, STILL)
        self.assertEqual(planner.locked, "step_shift_mismatch")

    def test_upper_limit_accepts_only_resolved_gaps(self):
        for gap, locked in (("resolved", None), ("unresolved", "step_motion_not_observed")):
            planner = StepPlanner(ClosedLoopTiltTests.POLICY)
            planner.plan(move("center", "up"), 0, STILL)
            planner.plan(move("center", "up"), 1, self.UNKNOWN)
            planner.plan(move("center", "up"), 1.3, {**STILL, "gap": gap, "missed": None})
            for t in (2, 3, 3.6):
                planner.plan(move("center", "up"), t, STILL)
            self.assertEqual(planner.locked, locked)
            self.assertEqual(planner.up_limit, locked is None)


class EgoMotionTrackingTests(unittest.TestCase):
    def acquire(self, tracker, x=.8):
        for t in (-.33, 0, .33, .66):  # four frames: its speed is measured before the first step
            decision = tracker.update([animal(x)], t, camera=STILL)
        self.assertEqual(decision["action"], "move")
        return decision["target_id"]

    def test_measured_view_shift_preserves_association(self):
        uncompensated = AnimalTracker(TrackingPolicy(smoothing=1, require_travel=False))
        self.acquire(uncompensated)
        self.assertEqual(uncompensated.update([animal(.55)], 1)["reason"], "target_not_matched")
        tracker = AnimalTracker(TrackingPolicy(smoothing=1, require_travel=False))
        original = self.acquire(tracker)
        result = tracker.update([animal(.55)], 1, camera={"shift": (-.25, 0), "moving": True})
        self.assertEqual(result["target_id"], original)
        self.assertEqual((result["reason"], result["action"]), ("camera_moving", "stop"))
        self.assertEqual(tracker.target["raw_center"], (.55, .5))

    def test_no_new_move_while_view_moves_then_resume_when_still(self):
        tracker = AnimalTracker(TrackingPolicy(smoothing=1, require_travel=False))
        self.acquire(tracker)
        moving = {"shift": (-.03, 0), "moving": True}
        self.assertEqual(tracker.update([animal(.77)], 1, camera=moving)["action"], "stop")
        self.assertEqual(tracker.update([animal(.74)], 1.33, camera=moving)["action"], "none")
        self.assertEqual(tracker.update([animal(.74)], 1.66, camera=STILL)["action"], "move")

    def test_oversized_shift_holds_instead_of_guessing(self):
        tracker = AnimalTracker(TrackingPolicy(smoothing=1, require_travel=False))
        self.acquire(tracker)
        result = tracker.update([animal(.4)], 1, camera={"shift": (-.4, 0), "moving": True})
        self.assertEqual((result["state"], result["reason"]), ("HOLD", "camera_shift_too_large"))

    def test_track_survives_a_pan_while_movement_evidence_relearns(self):
        # Recorded 2026-10-30 night deer, a moving blob only: nothing is detected while the view
        # pans, nor for ~1.7 s after, while the background is relearned. The same track resumes.
        tracker = AnimalTracker(TrackingPolicy(smoothing=1, motion_only_moves=True, require_travel=False))
        blob = lambda x: animal(x, label="motion", score=.35, area=.005)
        for i, x in enumerate((.85, .84, .83, .82, .81, .80)):
            decision = tracker.update([blob(x)], i / 3, camera=STILL)
        self.assertEqual(decision["action"], "move")
        original = decision["target_id"]
        pan = {"shift": (-.07, 0), "moving": True}
        for t, camera in ((2, pan), (7 / 3, pan), (8 / 3, STILL), (3, STILL), (10 / 3, STILL), (11 / 3, STILL)):
            self.assertNotEqual(tracker.update([], t, camera=camera)["state"], "LOST")
        resumed = [tracker.update([blob(x)], t, camera=STILL) for t, x in ((4, .66), (13 / 3, .65))]
        self.assertEqual([d["target_id"] for d in resumed], [original, original])
        # Pan frames do not count against the blob's persistence, so it may still turn the camera.
        self.assertEqual((resumed[-1]["reason"], resumed[-1]["action"]), ("target_off_center", "move"))

    def test_a_view_that_keeps_moving_still_loses_the_track(self):
        tracker = AnimalTracker(TrackingPolicy(smoothing=1, require_travel=False))
        self.acquire(tracker)
        states = [tracker.update([], 1 + i / 3, camera={"shift": (-.01, 0), "moving": True})["state"]
                  for i in range(13)]
        self.assertEqual(states.index("LOST"), 11)  # 4 s after the deer was last seen at 0.66

    def test_blob_track_continues_as_a_larger_model_box(self):
        # 2026-10-30: a blob-tracked deer boxed as "dog" 10× its blob area was rejected every other frame.
        tracker = AnimalTracker(TrackingPolicy(smoothing=1, require_travel=False))
        for t in (0, .33, .66):
            original = tracker.update([animal(.5, label="motion", score=.35, area=.005)], t, camera=STILL)["target_id"]
        result = tracker.update([animal(.51, label="dog", score=.5, area=.05)], 1, camera=STILL)
        self.assertEqual((result["target_id"], result["state"]), (original, "TRACKING"))
        # Box against box still keeps the size check.
        self.assertEqual(tracker.update([animal(.51, label="dog", area=.5)], 1.33, camera=STILL)["reason"],
                         "target_not_matched")

    def test_megadetector_animal_boxes_are_followed(self):
        tracker = AnimalTracker(TrackingPolicy(smoothing=1, require_travel=False))
        for t in (0, .33, .66, 1):
            result = tracker.update([animal(.8, label="animal", score=.7), animal(.2, label="vehicle", score=.9)], t, camera=STILL)
        self.assertEqual((result["state"], result["label"], result["action"]), ("TRACKING", "animal", "move"))
        self.assertGreater(result["center"][0], .5)

    def test_unknown_motion_does_not_compensate(self):
        tracker = AnimalTracker(TrackingPolicy(smoothing=1, require_travel=False))
        self.acquire(tracker)
        tracker.update([animal(.79)], 1, camera={"shift": None, "moving": None})
        self.assertEqual(tracker.target["raw_center"], (.79, .5))


class StepPlannerTests(unittest.TestCase):
    def test_unknown_or_moving_view_never_steps(self):
        planner = StepPlanner()
        for camera in (None, {"moving": None}, {"moving": True}):
            self.assertIsNone(planner.plan(move(), 10, camera)["command"])
        self.assertEqual(planner.steps, 0)

    def test_open_loop_spacing_and_executable_false(self):
        planner = StepPlanner(OPEN)
        first = planner.plan(move(), 10, STILL)
        self.assertEqual(first["command"], {"command": "device.pan_and_tilt", "direction": 2, "label": "right"})
        self.assertIs(first["executable"], False)
        self.assertEqual(planner.plan(move(), 11, STILL)["reason"], "step_interval")
        self.assertEqual(planner.plan(move(), 12.5, STILL)["reason"], "step")

    def test_excursion_budget_and_reverse_ledger(self):
        planner = StepPlanner(StepPolicy(closed_loop=False, max_net_steps=3))
        reasons = [planner.plan(move(), t * 2.5, STILL)["reason"] for t in range(5)]
        self.assertEqual(reasons, ["step"] * 3 + ["excursion_budget"] * 2)
        self.assertEqual(planner.plan(move("left"), 20, STILL)["reason"], "step")
        summary = planner.finish()
        self.assertEqual(summary["reverse_steps"], ["left", "left"])
        self.assertEqual((summary["return_home"], summary["executable"]), ("blocked_unverified", False))

    def test_tilt_requires_explicit_enable_and_pan_has_priority(self):
        self.assertEqual(StepPlanner(OPEN).plan(move("center", "down"), 0, STILL)["reason"], "tilt_disabled")
        planner = StepPlanner(StepPolicy(closed_loop=False, tilt_enabled=True))
        self.assertEqual(planner.plan(move("center", "down"), 0, STILL)["command"]["direction"], 4)
        self.assertEqual(planner.plan(move("left", "down"), 2.5, STILL)["command"]["label"], "left")

    def test_random_proposals_bounded_and_never_rotate360(self):
        for policy in (StepPolicy(closed_loop=False, tilt_enabled=True, max_up_steps=3),
                       StepPolicy(tilt_enabled=True, tilt_expected_step=.11, max_up_steps=3)):
            planner = StepPlanner(policy)
            rng = random.Random(11)
            now, sent = 0, []
            for _ in range(2000):
                now += rng.uniform(.05, .6)
                decision = move(rng.choice(["left", "right", "center"]), rng.choice(["up", "down", "center"]))
                camera = rng.choice([STILL, {"shift": (-.118, 0), "moving": True}, {"shift": None, "moving": None}])
                plan = planner.plan(decision, now, camera)
                if plan["command"]:
                    sent.append((now, plan["command"]["direction"]))
                self.assertLessEqual(max(map(abs, planner.ledger.values())), policy.max_net_steps)
            self.assertLessEqual(len(sent), policy.max_steps)
            self.assertTrue(set(d for _, d in sent) <= set(DIRECTIONS.values()))
            self.assertNotIn(0, DIRECTIONS.values())
            if not policy.closed_loop:
                self.assertTrue(all(b - a >= 2.5 for (a, _), (b, _) in zip(sent, sent[1:])))

    def test_invalid_step_policy_rejected(self):
        for values in ({"step_tolerance": 1}, {"max_steps": 0}, {"max_net_steps": True},
                       {"step_interval": float("inf")}, {"tilt_enabled": 1}, {"closed_loop": "yes"},
                       {"settle_frames": 0}, {"expected_step": .6}):
            with self.assertRaises(ValueError):
                StepPolicy(**values)


class ClosedLoopStepTests(unittest.TestCase):
    """Next step only after the commanded motion is seen, matches the measured step, and settles."""
    def stepped(self):
        planner = StepPlanner()
        self.assertEqual(planner.plan(move(), 0, STILL)["reason"], "step")
        return planner

    def test_verified_step_unblocks_next(self):
        planner = self.stepped()
        self.assertEqual(planner.plan(move(), 1.0, STILL)["reason"], "awaiting_step_motion")
        # RIGHT turns the view right: content moves left by about one measured step.
        self.assertEqual(planner.plan(move(), 1.8, {"shift": (-.118, .004), "moving": True})["reason"],
                         "awaiting_step_settle")
        self.assertEqual(planner.plan(move(), 2.1, STILL)["reason"], "awaiting_step_settle")
        self.assertEqual(planner.plan(move(), 2.4, STILL)["reason"], "step")
        self.assertIsNone(planner.locked)

    def test_no_observed_motion_locks_session(self):
        planner = self.stepped()
        self.assertEqual(planner.plan(move(), 3.0, STILL)["reason"], "awaiting_step_motion")
        self.assertEqual(planner.plan(move(), 3.6, STILL)["reason"], "step_motion_not_observed")
        self.assertIsNone(planner.plan(move(), 20, STILL)["command"])
        self.assertEqual(planner.finish()["locked"], "step_motion_not_observed")

    def test_recorded_steps_with_blur_drift_are_accepted(self):
        # 2026-11-04 06:05: 0.156 along with 0.034 cross-axis from one blurred frame; daytime steps measure short.
        for shift in ((-.156, .034), (-.045, 0), (-.19, -.05)):
            planner = self.stepped()
            planner.plan(move(), 1.8, {"shift": shift, "moving": True})
            planner.plan(move(), 2.1, STILL)
            self.assertEqual(planner.plan(move(), 2.4, STILL)["reason"], "step", shift)
            self.assertEqual(planner.measured["along"], -shift[0])

    def test_wrong_direction_or_size_locks_session(self):
        for shift in ((.118, 0), (-.03, 0), (-.25, 0), (-.118, .08)):
            planner = self.stepped()
            planner.plan(move(), 1.8, {"shift": shift, "moving": True})
            planner.plan(move(), 2.1, STILL)
            self.assertEqual(planner.plan(move(), 2.4, STILL)["reason"], "step_shift_mismatch", shift)

    def test_motion_that_does_not_settle_locks_session(self):
        planner = self.stepped()
        moving = {"shift": (-.04, 0), "moving": True}
        for t in (1.8, 2.5, 3.2):
            planner.plan(move(), t, moving)
        self.assertEqual(planner.plan(move(), 3.9, moving)["reason"], "step_not_settled")

    def test_unmeasurable_frame_resets_settle_count(self):
        planner = self.stepped()
        planner.plan(move(), 1.8, {"shift": (-.118, 0), "moving": True})
        planner.plan(move(), 2.1, STILL)
        self.assertEqual(planner.plan(move(), 2.4, {"shift": None, "moving": None})["reason"], "awaiting_step_settle")
        planner.plan(move(), 2.7, STILL)
        self.assertEqual(planner.plan(move(), 3.0, STILL)["reason"], "step")



class PairedStepTests(unittest.TestCase):
    """Two pan commands in a row. S340, 2026-12-29: 0.5 s apart moved 0.235 in one go, 0 s apart only 0.118."""
    FAST = {"action": "move", "horizontal": "left", "vertical": "center", "speed": [-.06, 0], "aim": [-.3, 0]}

    def start(self, decision=None, **policy):
        planner = StepPlanner(StepPolicy(burst_spacing=.5, **policy))
        return planner, planner.plan(decision or self.FAST, 0, STILL)

    def feed(self, planner, shifts, start, decision=None, step=1 / 3):
        """Frames after `start`; returns (reasons, seconds of the last frame)."""
        reasons, now = [], start
        for dx in shifts:
            now += step
            camera = {"shift": (dx, 0), "moving": abs(dx) >= .02, "response": .9}
            reasons.append(planner.plan(decision or {"action": "none"}, now, camera)["reason"])
        return reasons, now

    def test_second_command_follows_after_the_spacing_and_both_are_verified(self):
        planner, first = self.start()
        self.assertEqual(first["command"]["label"], "left")
        self.assertIsNone(planner.plan({"action": "none"}, .33, STILL)["command"])  # too early: it would be lost
        second = planner.plan({"action": "none"}, .67, STILL)
        self.assertEqual((second["reason"], second["command"]["label"], second["ledger"]["pan"]), ("second_step", "left", -2))
        reasons, _ = self.feed(planner, (0, 0, .08, .1, .055, 0, 0), .67)
        self.assertNotIn("second_step", reasons)
        self.assertIsNone(planner.pending)
        self.assertEqual((planner.locked, planner.ledger["pan"], planner.measured["steps"]), (None, -2, 2))

    def test_a_pause_between_the_two_motions_is_not_the_end(self):
        planner, _ = self.start()
        planner.plan({"action": "none"}, .67, STILL)
        reasons, now = self.feed(planner, (0, 0, .118, 0, 0), .67)
        self.assertEqual(reasons[-1], "awaiting_second_step")
        self.feed(planner, (.118, 0, 0), now)
        self.assertEqual((planner.pending, planner.locked, planner.ledger["pan"]), (None, None, -2))

    def test_a_lost_second_step_is_counted_as_one_and_not_tried_again(self):
        planner, _ = self.start()
        planner.plan({"action": "none"}, .67, STILL)
        _, now = self.feed(planner, (0, 0, .118) + (0,) * 12, .67)
        self.assertEqual((planner.pending, planner.locked, planner.ledger["pan"]), (None, None, -1))
        self.assertEqual(planner.plan(self.FAST, now + .3, STILL)["reason"], "step")
        self.assertIsNone(planner.plan({"action": "none"}, now + 1, STILL)["command"])

    def test_no_second_command_once_the_view_moves_or_the_time_has_passed(self):
        for camera, at in ((dict(STILL, shift=(.05, 0), moving=True), .67), (STILL, 1.6)):
            planner, _ = self.start()
            self.assertIsNone(planner.plan({"action": "none"}, at, camera)["command"])
            self.assertIsNone(planner.plan({"action": "none"}, at + .33, STILL)["command"])
            self.assertEqual(planner.ledger["pan"], -1)

    def test_still_near_returning_or_unmeasured_cameras_step_once(self):
        slow, near = dict(self.FAST, speed=[0, 0]), dict(self.FAST, aim=[-.12, 0], speed=[-.02, 0])
        back = dict(self.FAST, speed=[.03, 0])  # off to the left but walking back
        for decision, policy in ((slow, {}), (near, {}), (back, {}), (self.FAST, {"max_net_steps": 1}),
                                 (self.FAST, {"max_steps": 1})):
            planner, first = self.start(decision, **policy)
            self.assertIsNotNone(first["command"])
            self.assertIsNone(planner.plan({"action": "none"}, .67, STILL)["command"])
        planner = StepPlanner()
        planner.plan(self.FAST, 0, STILL)
        self.assertIsNone(planner.plan({"action": "none"}, .67, STILL)["command"])

    def test_cancelled_pair_sends_no_second_command(self):
        planner, _ = self.start()
        planner.cancel_second()
        self.assertIsNone(planner.plan({"action": "none"}, .67, STILL)["command"])
        self.assertEqual(planner.ledger["pan"], -1)

    def test_invalid_burst_policy_rejected(self):
        for options in ({"burst_spacing": -1}, {"burst_spacing": 1.3}, {"burst_spacing": .5, "burst_window": 9}):
            with self.assertRaises(ValueError):
                StepPolicy(**options)


class ChainTests(unittest.TestCase):
    """Pan and tilt commands in turn. S340, 2027-01-01: four such chains, 0.7 s apart, were all carried out."""
    POLICY = dict(expected_step=.145, tilt_enabled=True, tilt_expected_step=.111, max_up_steps=2,
                  burst_spacing=.5, chain_spacing=.65)

    def go(self, aim, seconds=2.4, came=None, **policy):
        """An animal standing at `aim`; returns (planner, [(time, label)]) until the chain was verified.

        came: how many of the commands the camera carries out, 0.5 s each, from 1.9 s after the first."""
        planner, sent, view, now = StepPlanner(StepPolicy(**{**self.POLICY, **policy})), [], [0.0, 0.0], 0.0
        while now < 9:
            done = [0.0, 0.0]
            for i, (_, label) in enumerate(sent[:came]):
                axis, delta = AXIS[label]
                index = 0 if axis == "pan" else 1
                done[index] += delta * (.145, .111)[index] * min(1, max(0, (now - 1.9 - .7 * i) / .5))
            shift = [v - d for v, d in zip(view, done)]
            view, moving = done, max(map(abs, shift)) >= .02
            decision = {"action": "none"} if moving or now > seconds else {
                "action": "move", "aim": [a - v for a, v in zip(aim, view)], "speed": [0, 0]}
            plan = planner.plan(decision, now, {"shift": tuple(shift), "moving": moving})
            if plan["command"]:
                sent.append((now, plan["command"]["label"]))
            elif planner.pending is None:
                break
            now += 1 / 3
        return planner, sent

    def test_both_axes_go_out_before_the_first_one_shows(self):
        planner, sent = self.go((.15, -.13))
        self.assertEqual(sorted(label for _, label in sent), ["right", "up"])
        self.assertAlmostEqual(sent[1][0] - sent[0][0], 2 / 3, places=2)
        self.assertEqual((planner.pending, planner.locked, planner.ledger), (None, None, {"pan": 1, "tilt": -1}))
        self.assertEqual(planner.measured["steps"], 2)

    def test_at_most_two_commands_each_way_and_tilts_a_second_apart(self):
        planner, sent = self.go((.6, .6))
        labels = [label for _, label in sent]
        self.assertLessEqual(max(labels.count("right"), labels.count("down")), 2)
        down = [t for t, label in sent if label == "down"]
        self.assertTrue(all(b - a >= 1 for a, b in zip(down, down[1:])))
        self.assertEqual((planner.locked, planner.ledger), (None, {"pan": labels.count("right"), "tilt": labels.count("down")}))

    def test_steps_on_their_way_are_counted(self):
        # One step off: the step already sent is enough, although the picture still shows the animal off centre.
        self.assertEqual(len(self.go((.15, 0))[1]), 1)
        self.assertEqual(len(self.go((.24, 0))[1]), 1)  # the rest (0.095) is less than chain_aim
        self.assertEqual(len(self.go((.33, 0))[1]), 2)

    def test_a_missing_command_is_taken_off_the_ledger_and_ends_chains(self):
        planner, sent = self.go((.15, -.13), came=1)
        first = AXIS[sent[0][1]][0]
        self.assertEqual(len(sent), 2)
        self.assertIsNone(planner.locked)
        self.assertEqual([axis for axis, count in planner.ledger.items() if count], [first])
        self.assertTrue(planner.burst_lost)
        self.assertFalse(planner.up_limit or planner.down_limit)  # a lost command says nothing about the limit

    def test_no_chain_without_a_measured_camera_while_returning_or_once_cancelled(self):
        self.assertEqual(len(self.go((.15, -.13), chain_spacing=0)[1]), 1)
        home = {"action": "move", "horizontal": "left", "vertical": "center", "aim": [-.3, -.3], "speed": [0, 0]}
        planner = StepPlanner(StepPolicy(**self.POLICY))
        planner.ledger["pan"] = 2
        self.assertIsNotNone(planner.plan(home, 0, STILL, returning=True)["command"])
        self.assertIsNone(planner.plan(home, .7, STILL, returning=True)["command"])
        planner = StepPlanner(StepPolicy(**self.POLICY))
        planner.plan(home, 0, STILL)
        planner.cancel_second()
        self.assertIsNone(planner.plan(home, .7, STILL)["command"])

    def test_invalid_chain_policy_rejected(self):
        for options in ({"chain_spacing": -1}, {"chain_spacing": 1.2}, {"chain_spacing": .7, "chain_window": 9},
                        {"chain_axis_steps": 3}):
            with self.assertRaises(ValueError):
                StepPolicy(**options)


class CentreTests(unittest.TestCase):
    """The goal: the animal in the middle of the picture, whatever step gets it closest."""
    POLICY = dict(expected_step=.145, tilt_enabled=True, tilt_expected_step=.1, max_up_steps=2, burst_spacing=.5)

    def label(self, aim, speed=(0, 0), planner=None, **policy):
        planner = planner or StepPlanner(StepPolicy(**{**self.POLICY, **policy}))
        result = planner.plan({"action": "move", "aim": list(aim), "speed": list(speed)}, 0, STILL)
        return (result["command"] or {}).get("label"), result["reason"]

    def test_a_still_animal_is_stepped_to_only_when_that_brings_it_closer(self):
        # 2026-12-31 a deer stood 0.11 off the middle for half a minute (S340 09:47, E42 10:10).
        self.assertEqual(self.label((-.11, 0)), ("left", "step"))
        self.assertEqual(self.label((.08, .05)), (None, "nearest_to_centre"))  # a step would only swap sides
        self.assertEqual(self.label((-.11 + .145, 0))[0], None)  # and after the step it rests

    def test_the_axis_that_is_further_off_goes_first(self):
        # 2026-12-31 09:47: 0.17 right and 0.32 low; it panned, and the deer left at the bottom.
        self.assertEqual(self.label((.17, .32))[0], "down")
        self.assertEqual(self.label((.3, .1))[0], "right")
        self.assertEqual(self.label((.02, -.12))[0], "up")

    def test_no_step_towards_an_animal_walking_in(self):
        self.assertEqual(self.label((.12, 0), (-.08, 0))[0], None)

    def test_two_steps_only_after_an_animal_walking_away(self):
        for speed, count in (((.06, 0), 2), ((0, 0), 1), ((-.03, 0), 1)):
            planner = StepPlanner(StepPolicy(**self.POLICY))
            self.assertEqual(self.label((.33, 0), speed, planner)[0], "right")
            self.assertEqual(planner.pending["second"], count == 2)

    def test_the_second_step_is_dropped_when_the_animal_turns(self):
        planner = StepPlanner(StepPolicy(**self.POLICY))
        self.label((.33, 0), (.06, 0), planner)
        turned = {"action": "move", "aim": [.1, 0], "speed": [-.05, 0]}
        self.assertIsNone(planner.plan(turned, .67, STILL)["command"])
        self.assertIsNone(planner.plan({"action": "none"}, 1, STILL)["command"])

    def test_a_used_up_axis_leaves_the_other_one(self):
        self.assertEqual(self.label((.2, -.3), max_up_steps=0)[0], "right")
        self.assertEqual(self.label((0, -.3), max_up_steps=0), (None, "upper_limit"))
        self.assertEqual(self.label((0, .3), tilt_enabled=False), (None, "tilt_disabled"))

    def test_the_lower_limit_is_not_a_fault_and_ends_with_a_step_up(self):
        planner = StepPlanner(StepPolicy(**self.POLICY))
        low, high = ({"action": "move", "aim": [0, y], "speed": [0, 0]} for y in (.3, -.3))
        planner.plan(low, 0, STILL)
        for t in (1, 2, 3, 3.6):
            result = planner.plan(low, t, STILL)
        self.assertEqual((planner.locked, planner.ledger["tilt"], result["reason"]), (None, 0, "lower_limit"))
        planner.plan(high, 4, STILL)
        planner.plan({"action": "none"}, 6, {"shift": (0, .1), "moving": True})
        for t in (6.3, 6.6):
            planner.plan({"action": "none"}, t, STILL)
        self.assertEqual((planner.pending, planner.down_limit), (None, False))

    def test_a_missing_step_down_on_the_way_home_is_a_fault(self):
        planner = StepPlanner(StepPolicy(**self.POLICY))
        planner.ledger["tilt"] = -1
        home = {"action": "move", "horizontal": "center", "vertical": "down"}
        for t in (0, 1, 2, 3, 3.6):
            planner.plan(home, t, STILL, returning=True)
        self.assertEqual(planner.locked, "step_motion_not_observed")

    def test_invalid_centre_policy_rejected(self):
        for options in ({"centre_aim": .5}, {"edge_offset": .5}, {"speed_trust": 2}, {"next_step_seconds": -1}):
            with self.assertRaises(ValueError):
                StepPolicy(**options)


class TriggerContextTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.ObserverTests.asyncSetUp
    asyncTearDown = fixtures.ObserverTests.asyncTearDown

    def event(self, name, serial="selected123", state=True):
        self.ws.incoming.put_nowait(json.dumps({"type": "event", "event": {
            "source": "device", "serialNumber": serial, "event": name, "state": state}}))

    async def test_reader_records_only_selected_true_native_events(self):
        self.event("person detected", "another")
        self.event("person detected", state=False)
        self.event("motion detected")
        await asyncio.sleep(.02)
        self.assertEqual(trigger_context(self.client.device_events, 0)["category"], "motion_only")
        self.event("person detected")
        await asyncio.sleep(.02)
        context = trigger_context(self.client.device_events, 0)
        self.assertEqual(context, {"native_events": ["motion detected", "person detected"],
                                   "category": "person_associated"})
        self.assertEqual(trigger_context(self.client.device_events, float("inf"))["native_events"], [])

    async def test_ptz_and_settings_commands_are_structurally_refused(self):
        for command in ("device.pan_and_tilt", "device.preset_position", "device.set_property", "device.calibrate"):
            with self.assertRaises(ValueError):
                await self.client.command(command, serialNumber="selected123")
        self.assertFalse(any("pan" in c or "preset" in c or "set_property" in c or "calibrate" in c for c in self.ws.commands))

    async def test_pilot_reports_category_and_motion_only_candidates(self):
        self.config.cooldown_seconds = .001
        results = [{"frames": 3, "inferences": 3, "detections": 0, "skipped": False},
                   {"frames": 3, "inferences": 3, "detections": 2, "skipped": False}]
        inspected = AsyncMock(return_value={"driver_connected": True, "push_connected": True,
                                            "stream_running": False, "ownership_marker_present": False})
        with patch("wildlife_tracker.supervised.connect", AsyncMock(return_value=self.client)), \
             patch("wildlife_tracker.supervised.inspect_selected", inspected), \
             patch("wildlife_tracker.__main__.collect_stream", AsyncMock(side_effect=results)), \
             patch("wildlife_tracker.supervised.log") as recorded:
            task = asyncio.create_task(pilot(self.config, 2, 2, confirm=AsyncMock(return_value=True)))
            await asyncio.sleep(.03)
            self.event("person detected")
            self.event("motion detected")
            # Wait for the first session: pilot drains events that arrive before its cooldown ends,
            # and a fixed sleep lost that race on a slower CI runner.
            for _ in range(200):
                if any(c.args[0] == "pilot_session" for c in recorded.call_args_list):
                    break
                await asyncio.sleep(.01)
            # Simulate the person event ageing out of the 5-second context window.
            self.client.device_events.clear()
            while not task.done():
                self.event("motion detected")
                await asyncio.wait({task}, timeout=.05)
            await task
        sessions = [c.kwargs for c in recorded.call_args_list if c.args[0] == "pilot_session"]
        self.assertEqual([s["trigger"]["category"] for s in sessions], ["person_associated", "motion_only"])
        triggers = [c.kwargs for c in recorded.call_args_list if c.args[0] == "pilot_trigger"]
        self.assertTrue(all(t["utc"].endswith("Z") for t in triggers))
        summary = [c.kwargs for c in recorded.call_args_list if c.args[0] == "pilot_complete"][0]
        self.assertEqual(summary["trigger_categories"], {"person_associated": 1, "vehicle_associated": 0, "motion_only": 1})
        self.assertEqual(summary["motion_only_sessions_with_candidates"], 1)
        self.assertIs(summary["automatic_ptz"], False)


class DryRunStepIntegrationTests(unittest.IsolatedAsyncioTestCase):
    asyncTearDown = fixtures.ObserverTests.asyncTearDown

    async def asyncSetUp(self):
        await fixtures.ObserverTests.asyncSetUp(self)
        fixtures.standing_deer_may_be_followed(self)

    async def run_session(self, camera):
        from wildlife_tracker.__main__ import collect_stream
        self.ws.video_payload = subprocess.check_output(["ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=12:duration=3", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-f", "h264", "pipe:1"])
        class FakeDetector:
            def __init__(self):
                self.camera = None
            async def start(self):
                pass
            def submit(self, frame):
                pass
            async def result(self, timeout):
                self.camera = camera
                return [animal()]
            def close(self):
                pass
        with patch("wildlife_tracker.__main__.log") as recorded:
            result = await collect_stream(self.client, self.config, detector=FakeDetector(), duration=1.5)
        return result, recorded

    async def test_still_view_logs_would_send_without_sending(self):
        result, recorded = await self.run_session(STILL)
        plans = [c.kwargs for c in recorded.call_args_list if c.args[0] == "ptz_dry_run"]
        self.assertTrue(any(p.get("would_send", {}).get("label") == "right" for p in plans))
        self.assertGreaterEqual(result["planned_steps"], 1)
        self.assertEqual(result["labels"]["deer"]["max_score"], .8)
        self.assertGreater(result["camera_motion"]["known_frames"], 0)
        self.assertIs(result["control_enabled"], False)
        self.assertTrue(all("pan" not in c and "preset" not in c and "set_property" not in c for c in self.ws.commands))
        self.assertFalse(self.ws.stream)
        self.assertFalse(self.marker.exists())

    async def test_moving_view_plans_no_step(self):
        result, recorded = await self.run_session({"shift": (-.05, 0), "response": .8, "moving": True})
        self.assertEqual(result["planned_steps"], 0)
        self.assertGreater(result["camera_motion"]["moving_frames"], 0)
        self.assertTrue(any(c.args[0] == "camera_motion" and c.kwargs["moving"] for c in recorded.call_args_list))


class ClosedLoopTiltTests(unittest.TestCase):
    """UP/DOWN with a measured step and the S340's mechanical upper limit (slope opposite)."""
    POLICY = StepPolicy(tilt_enabled=True, tilt_expected_step=.11, max_up_steps=2)
    UP_SHIFT = {"shift": (0.0, .11), "response": .9, "moving": True}  # view up → content down

    def up(self, planner, t):
        return planner.plan(move("center", "up"), t, STILL)

    def test_verified_up_step(self):
        planner = StepPlanner(self.POLICY)
        self.assertEqual(self.up(planner, 0)["command"]["direction"], 3)
        planner.plan(move("center", "up"), 1.8, self.UP_SHIFT)
        planner.plan(move("center", "up"), 2.1, STILL)
        self.assertEqual(self.up(planner, 2.4)["reason"], "step")
        self.assertEqual(planner.ledger["tilt"], -2)

    def test_upper_limit_is_not_a_fault(self):
        planner = StepPlanner(self.POLICY)
        self.up(planner, 0)
        for t in (1, 2, 3, 3.6):
            result = self.up(planner, t)
        self.assertIsNone(planner.locked)
        self.assertTrue(planner.up_limit)
        self.assertEqual(planner.ledger["tilt"], 0)  # the step that did nothing is not counted
        self.assertEqual(result["reason"], "upper_limit")
        self.assertEqual(planner.plan(move("left"), 4, STILL)["reason"], "step")  # pan still follows

    def test_unmeasurable_wait_is_still_uncertain(self):
        planner = StepPlanner(self.POLICY)
        self.up(planner, 0)
        planner.plan(move("center", "up"), 1, {"shift": None, "moving": None})
        for t in (2, 3, 3.6):
            self.up(planner, t)
        self.assertEqual(planner.locked, "step_motion_not_observed")

    def test_measured_up_steps_cap(self):
        planner = StepPlanner(self.POLICY)
        t = 0
        for _ in range(2):
            self.up(planner, t)
            planner.plan(move("center", "up"), t + 1.8, self.UP_SHIFT)
            planner.plan(move("center", "up"), t + 2.1, STILL)
            planner.plan(move("center", "up"), t + 2.4, STILL)
            t += 3
        self.assertEqual(planner.ledger["tilt"], -2)
        self.assertEqual(self.up(planner, t)["reason"], "upper_limit")
        self.assertEqual(planner.plan(move("center", "down"), t, STILL)["command"]["direction"], 4)

    def test_wrong_tilt_direction_locks(self):
        planner = StepPlanner(self.POLICY)
        self.up(planner, 0)
        planner.plan(move("center", "up"), 1.8, {"shift": (0.0, -.11), "moving": True})
        planner.plan(move("center", "up"), 2.1, STILL)
        planner.plan(move("center", "up"), 2.4, STILL)
        self.assertEqual(planner.locked, "step_shift_mismatch")

    def test_tilt_needs_measured_step(self):
        with self.assertRaises(ValueError):
            StepPolicy(tilt_enabled=True)
        for values in ({"max_up_steps": 9}, {"tilt_expected_step": .6}, {"max_up_steps": True}):
            with self.assertRaises(ValueError):
                StepPolicy(**values)
        self.assertEqual(StepPlanner(StepPolicy(tilt_enabled=True, tilt_expected_step=.1)).plan(
            move("center", "up"), 0, STILL)["reason"], "upper_limit")  # 0 measured up steps: never up

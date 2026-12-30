"""Synthetic trajectories test the policy, not wildlife detector accuracy."""
import math
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildlife_tracker.tracking import AnimalTracker, TrackingPolicy


def animal(x=.8, y=.5, label="deer", score=.8, area=.1):
    return {"label": label, "score": score, "area": area, "center": [x, y]}


class TrackingTests(unittest.TestCase):
    def tracker(self, **options):
        # Most synthetic targets stand still; the travel rule has its own tests below.
        options.setdefault("require_travel", False)
        return AnimalTracker(TrackingPolicy(smoothing=1, **options))

    def acquire(self, tracker, value=None):
        value = animal() if value is None else value
        outputs = [tracker.update([value], t) for t in (0, .33, .66)]
        self.assertEqual([x["action"] for x in outputs[:2]], ["none", "none"])
        return outputs[-1]

    def test_a_box_that_never_moves_never_turns_the_camera(self):
        # 2026-11-30 E42 night: "animal" 0.67 at (0.56, 0.28), center within 0.003 for 125 frames.
        tracker = AnimalTracker(TrackingPolicy(smoothing=1))
        jitter = (0, .002, -.001, .003, -.002)
        decisions = [tracker.update([animal(.72 + jitter[i % 5], .3, "animal", .67)], i / 3) for i in range(120)]
        self.assertFalse(any(d["action"] == "move" for d in decisions))
        self.assertEqual(decisions[-1]["reason"], "awaiting_travel")
        self.assertEqual(len({d["target_id"] for d in decisions}), 1)

    def test_a_very_confident_still_animal_is_followed_without_travel(self):
        # 2026-12-10 15:57: a deer grazing still at the left edge, scored 0.97.
        tracker = AnimalTracker(TrackingPolicy(smoothing=1))
        decisions = [tracker.update([animal(.14, .35, "animal", .97)], i / 3) for i in range(3)]
        self.assertEqual((decisions[-1]["reason"], decisions[-1]["horizontal"]), ("target_off_center", "left"))

    def test_travel_since_acquisition_unlocks_the_first_step(self):
        tracker = AnimalTracker(TrackingPolicy(smoothing=1))
        reasons = [tracker.update([animal(.72 + .01 * i)], i / 3)["reason"] for i in range(6)]
        self.assertEqual(reasons[:5], ["confirming_target"] * 2 + ["awaiting_travel"] * 2 + ["target_off_center"])

    def test_our_own_pan_is_not_travel(self):
        tracker = AnimalTracker(TrackingPolicy(smoothing=1))
        still = {"shift": (0, 0), "moving": False}
        for i in range(3):
            tracker.update([animal(.8)], i / 3, camera=still)
        # The view pans right by one step: the fixed object appears 0.12 further left.
        tracker.update([animal(.68)], 1, camera={"shift": (-.12, 0), "moving": True})
        decisions = [tracker.update([animal(.68)], 2 + i / 3, camera=still) for i in range(6)]
        self.assertEqual({d["reason"] for d in decisions}, {"awaiting_travel"})

    def test_confirm_before_follow_and_finish_proposes_stop(self):
        tracker = self.tracker()
        decision = self.acquire(tracker)
        self.assertEqual((decision["action"], decision["horizontal"]), ("move", "right"))
        self.assertIs(decision["control_enabled"], False)
        self.assertEqual(tracker.finish()["action"], "stop")
        self.assertEqual(tracker.finish()["action"], "none")

    def test_keep_original_when_larger_distant_animal_appears(self):
        tracker = self.tracker()
        original = self.acquire(tracker)["target_id"]
        result = tracker.update([animal(.15, area=.4, score=.99), animal(.78)], 1)
        self.assertEqual(result["target_id"], original)
        self.assertEqual(tracker.target["raw_center"], (.78, .5))

    def test_crossing_ambiguity_stops_and_requires_fresh_confirmation(self):
        tracker = self.tracker()
        self.acquire(tracker)
        result = tracker.update([animal(.78), animal(.82)], 1)
        self.assertEqual((result["reason"], result["action"]), ("ambiguous_targets", "stop"))
        self.assertEqual(tracker.update([animal(.8)], 1.33)["action"], "none")
        self.assertEqual(tracker.update([animal(.8)], 1.66)["action"], "move")

    def test_missing_frame_stops_without_immediate_target_switch(self):
        tracker = self.tracker()
        original = self.acquire(tracker)["target_id"]
        result = tracker.update([animal(.1, label="raccoon")], 1)
        self.assertEqual((result["state"], result["action"]), ("HOLD", "stop"))
        self.assertEqual(result["target_id"], original)
        self.assertEqual(tracker.update([], 1.33)["action"], "none")
        self.assertEqual(tracker.update([], 2.67)["state"], "LOST")
        replacement = tracker.update([animal(.1, label="raccoon")], 3)
        self.assertEqual(replacement["state"], "ACQUIRING")
        self.assertNotEqual(replacement["target_id"], original)
        self.assertEqual(replacement["return_home"], "blocked_unverified")

    def test_size_jump_does_not_steal_target(self):
        tracker = self.tracker()
        self.acquire(tracker)
        self.assertEqual(tracker.update([animal(area=.8)], 1)["reason"], "target_not_matched")

    def test_species_flip_keeps_geometric_track_and_votes_label(self):
        # Real S340 footage: one deer labelled dog/cat/squirrel frame to frame.
        tracker = self.tracker()
        original = self.acquire(tracker, animal(label="deer"))["target_id"]
        for t, label in ((1, "dog"), (1.33, "cat"), (1.66, "squirrel")):
            result = tracker.update([animal(.79, label=label, score=.5)], t)
            self.assertEqual(result["target_id"], original)
        self.assertEqual(result["label"], "deer")  # 3 × 0.8 outweighs single 0.5 votes

    def test_multi_label_duplicate_box_is_one_object(self):
        tracker = self.tracker()
        self.acquire(tracker)
        result = tracker.update([animal(.79, label="dog", score=.5), animal(.79, label="deer", score=.45)], 1)
        self.assertNotEqual(result["reason"], "ambiguous_targets")
        self.assertEqual(result["state"], "TRACKING")

    def test_low_scores_continue_but_never_start_or_move(self):
        tracker = self.tracker()
        for t in (0, .33, .66, 1):
            self.assertEqual(tracker.update([animal(score=.2)], t)["state"], "EMPTY")  # below 0.3 to start
        tracker = self.tracker()
        tracker.update([animal(score=.35)], 0)
        for t in (.33, .66, 1):
            result = tracker.update([animal(score=.15)], t)  # ≥0.12 continues the track
        self.assertEqual((result["state"], result["reason"], result["action"]),
                         ("TRACKING", "awaiting_confident_detection", "none"))
        self.assertEqual(tracker.update([animal(score=.45)], 1.33)["action"], "move")  # best now ≥0.4

    def test_recorded_deer_sequence_is_tracked(self):
        # Detection numbers from recorded clip 15b8ff38 (deer walking left), floor 0.1, 3 FPS.
        sequence = [(5.67, "cat", .10, .70, .59, .023), (6.00, "cat", .12, .68, .61, .030),
                    (6.33, "dog", .18, .66, .63, .040), (6.67, "dog", .41, .63, .66, .041),
                    (7.00, "cat", .20, .61, .66, .060), (7.33, "squirrel", .15, .56, .69, .048),
                    (7.67, "dog", .63, .53, .73, .068), (8.00, "squirrel", .31, .48, .75, .061),
                    (8.33, "squirrel", .24, .45, .78, .070), (8.67, "squirrel", .45, .40, .80, .068),
                    (9.00, "dog", .60, .36, .84, .084), (9.33, "dog", .49, .32, .86, .079),
                    (9.67, "dog", .17, .28, .87, .073), (10.00, "squirrel", .25, .24, .89, .064),
                    (10.33, "dog", .37, .20, .90, .056), (10.67, "dog", .30, .17, .92, .049),
                    (11.00, "cat", .24, .12, .92, .039)]
        tracker = AnimalTracker()
        states = [tracker.update([animal(x, y, label, score, area)], t)
                  for t, label, score, x, y, area in sequence]
        self.assertEqual(len({s["target_id"] for s in states if s["target_id"]}), 1)
        self.assertGreaterEqual(sum(s["state"] == "TRACKING" for s in states), 6)
        self.assertTrue(any(s["action"] == "move" and s["horizontal"] == "left" for s in states))

    def test_dead_zone_hysteresis_suppresses_boundary_jitter(self):
        tracker = self.tracker(minimum_speed=1)  # hysteresis alone; the lead has its own tests
        self.acquire(tracker, animal(.67))
        # Stay moving until entering the smaller inner zone.
        self.assertNotEqual(tracker.update([animal(.60)], 1)["action"], "stop")
        self.assertEqual(tracker.update([animal(.57)], 1.33)["action"], "stop")
        for i, x in enumerate((.59, .64, .60, .64)):
            self.assertEqual(tracker.update([animal(x)], 1.66 + i * .33)["action"], "none")

    def walk(self, start, speed, y=.5, frames=12, camera=None, **options):
        tracker = self.tracker(**options)
        return [tracker.update([animal(start + speed * i / 3, y, area=.02)], i / 3, camera=camera)
                for i in range(frames)]

    def test_a_walking_animal_is_led(self):
        # 2026-12-29 03:46: 0.04 widths/s to the left; the pan used to wait for x < 0.35.
        still = {"shift": (0, 0), "moving": False}
        led = next(i for i, d in enumerate(self.walk(.47, -.04, camera=still)) if d["action"] == "move")
        unled = next(i for i, d in enumerate(self.walk(.47, -.04, camera=still, frames=20, minimum_speed=1))
                     if d["action"] == "move")
        self.assertLessEqual(led, 5)
        self.assertGreaterEqual(unled - led, 5)  # 3 fps: more than 1.5 s earlier

    def test_walking_back_to_the_centre_needs_no_step(self):
        reasons = {d["reason"] for d in self.walk(.32, .06, frames=6)[3:]}
        self.assertEqual(reasons, {"inside_dead_zone"})

    def test_sideways_walk_postpones_tilt_unless_the_animal_is_nearly_out(self):
        low = self.walk(.55, -.025, y=.68, frames=5)
        self.assertEqual(low[-1]["reason"], "walking_sideways")
        self.assertFalse(any(d["action"] == "move" for d in low[3:]))
        out = self.walk(.55, -.025, y=.85, frames=5, proposal_interval=.1)
        self.assertEqual((out[-1]["action"], out[-1]["vertical"]), ("move", "down"))

    def test_a_dip_while_setting_off_does_not_spend_a_tilt(self):
        # 2026-12-29 03:46, recording: y passed 0.65 a second before the deer visibly walked left.
        path = [(.46, .62)] * 5 + [(.47, .65), (.46, .68), (.44, .68), (.41, .69), (.41, .69), (.38, .69), (.36, .69)]
        tracker = self.tracker()
        moves = [(d["horizontal"], d["vertical"]) for d in
                 (tracker.update([animal(x, y, area=.05)], i / 3) for i, (x, y) in enumerate(path)) if d["action"] == "move"]
        self.assertEqual(moves[0][0], "left")

    def test_a_still_animal_low_in_the_picture_gets_its_tilt(self):
        tracker = self.tracker()
        decisions = [tracker.update([animal(.5, .7)], i / 3) for i in range(9)]
        first = next(i for i, d in enumerate(decisions) if d["action"] == "move")
        self.assertEqual(decisions[first]["vertical"], "down")
        self.assertEqual(decisions[first - 1]["reason"], "confirming_tilt")

    def test_jitter_and_one_wrong_box_are_no_speed(self):
        tracker = self.tracker()
        for i in range(30):
            d = tracker.update([animal(.6 + (.015, -.015, 0, .01, -.01)[i % 5])], i / 3)
            self.assertEqual((d["speed"], d["action"]), (0, "none"))
        self.assertEqual(tracker.update([animal(.45)], 10)["speed"], 0)

    def test_our_own_pan_is_no_speed(self):
        tracker = self.tracker()
        x, speeds = .7, []
        for i in range(15):
            shift = (-.04, 0) if 6 <= i < 9 else (0, 0)
            x += shift[0]
            speeds.append(tracker.update([animal(x)], i / 3, camera={"shift": shift, "moving": bool(shift[0])})["speed"])
        self.assertEqual(set(speeds), {0})

    def test_unknown_view_motion_forgets_the_speed(self):
        tracker = self.tracker()
        for i in range(6):
            tracker.update([animal(.5 - .013 * i)], i / 3, camera={"shift": (0, 0), "moving": False})
        self.assertLess(tracker.target["speed"], 0)
        self.assertEqual(tracker.update([animal(.42)], 2, camera={"shift": None, "moving": None})["speed"], 0)

    def test_reversal_passes_through_stop(self):
        tracker = self.tracker(association_distance=.5)
        self.acquire(tracker, animal(.7))
        result = tracker.update([animal(.3)], 1.5)
        self.assertEqual((result["action"], result["reason"]), ("stop", "direction_reversal"))
        result = tracker.update([animal(.3)], 1.83)
        self.assertEqual((result["action"], result["horizontal"]), ("move", "left"))

    def test_proposal_rate_bound_over_long_jittered_sequence(self):
        tracker = self.tracker()
        rng = random.Random(7)
        times = []
        now = 0
        for _ in range(1000):
            now += rng.uniform(.01, .15)
            result = tracker.update([animal(.8 + rng.uniform(-.015, .015))], now)
            self.assertFalse(result["control_enabled"])
            if result["action"] == "move":
                times.append(now)
        self.assertGreater(len(times), 10)
        self.assertTrue(all(b - a >= .75 for a, b in zip(times, times[1:])))

    def test_single_axis_centering_stops_old_diagonal_before_rate_limit(self):
        tracker = self.tracker(association_distance=.5)
        self.acquire(tracker, animal(.8, .8))
        result = tracker.update([animal(.8, .57)], 1)
        self.assertEqual((result["action"], result["reason"]), ("stop", "axis_entered_dead_zone"))

    def test_frame_gap_and_stale_inference_pause(self):
        tracker = self.tracker()
        self.acquire(tracker)
        self.assertEqual(tracker.update([animal()], 1.8)["reason"], "frame_gap")
        tracker = self.tracker()
        self.acquire(tracker)
        self.assertEqual(tracker.update([animal()], 2.2, observed_at=.5)["reason"], "stale_result")
        self.assertEqual(tracker.update([animal()], 2.8)["state"], "LOST")

    def test_duplicate_frame_cannot_confirm_and_bad_clock_is_rejected(self):
        tracker = self.tracker()
        tracker.update([animal()], 0)
        self.assertEqual(tracker.update([animal()], .2, observed_at=0)["reason"], "repeated_or_old_frame")
        for now, observed in ((math.nan, 0), (.1, .1), (1, 2)):
            with self.assertRaises(ValueError):
                tracker.update([animal()], now, observed)

    def test_invalid_low_confidence_and_non_animal_inputs_never_acquire(self):
        tracker = self.tracker()
        values = [animal(score=.2), animal(label="person"), animal(x=math.nan), animal(area=0),
                  animal(x=2), {"label": "deer"}, None]
        for i in range(5):
            result = tracker.update(values, i * .3)
            self.assertEqual((result["state"], result["action"]), ("EMPTY", "none"))

    def test_invalid_policy_rejected(self):
        for values in ({"confirm_frames": 1}, {"smoothing": math.nan}, {"exit_dead_zone": .2}, {"proposal_interval": 0},
                       {"acquire_confidence": .5}, {"continue_confidence": .35}, {"duplicate_distance": .05}):
            with self.assertRaises(ValueError):
                TrackingPolicy(**values)

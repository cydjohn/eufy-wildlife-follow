"""Closed-loop following through a full observer session against a panning synthetic scene.

The fake camera pans by the measured S340 step (≈0.119 of the width) on each
command. A deer is fixed in world coordinates, so the detector reports where it
appears in the current view. This verifies control logic, ledger and return —
not real animal recall or real camera behavior.
"""
import asyncio
import json
import os
import pathlib
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

import test_observer as fixtures
import test_probe as scene_fixtures
from wildlife_tracker.__main__ import NoVideo, collect_stream
from wildlife_tracker.core import Config, EufySocket, Marker
from wildlife_tracker.follow import Drift, FollowController, Ledger, follow_available, ledger_clear
from wildlife_tracker.tracking import AnimalTracker
from wildlife_tracker.vision import HEIGHT, WIDTH

STEP = 76  # ≈ 0.119 × 640, the measured pan step
START = 400


class WorldDetector:
    """Deer at a fixed world position; view motion derived from the served frame offsets."""
    def __init__(self, decoder, world_x, visible_for=3.0, on_frame=None, world_y=None, visible_from=0.0, night=False):
        self.decoder = decoder
        self.world_x = world_x
        self.world_y = world_y  # None: stays at mid-height
        self.visible_from = time.monotonic() + visible_from
        self.night = night
        self.visible_until = time.monotonic() + visible_for
        self.on_frame = on_frame
        self.previous = None
        self.camera = None

    async def start(self):
        pass

    def submit(self, frame):
        self.offset, self.voffset = self.decoder.offsets[-1]

    async def result(self, timeout):
        if self.previous is None:
            self.camera = {"shift": None, "response": None, "moving": None}
        else:
            dx = (self.previous[0] - self.offset) / WIDTH   # view right → content left
            dy = (self.previous[1] - self.voffset) / HEIGHT  # view up → content down
            self.camera = {"shift": (round(dx, 4), round(dy, 4)), "response": .9,
                           "moving": max(abs(dx), abs(dy)) >= .02}
        self.previous = (self.offset, self.voffset)
        self.camera["grayscale"] = self.night
        if self.on_frame:
            self.on_frame(self)
        if not self.visible_from <= time.monotonic() <= self.visible_until:
            return []
        x = (self.world_x - self.offset) / WIDTH
        y = .5 if self.world_y is None else (self.world_y - self.voffset) / HEIGHT
        return [{"label": "deer", "score": .8, "area": .08, "center": [round(x, 3), round(y, 3)]}] if 0 <= x <= 1 and 0 <= y <= 1 else []

    def close(self):
        pass


class FollowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Config("ws://fake", "selected123", pathlib.Path(self.tmp.name))
        self.config.initial_target_seconds = 5
        self.config.target_loss_seconds = .6
        self.scene = scene_fixtures.Scene(step_pixels=STEP)
        self.ws = scene_fixtures.PanWS(self.scene)
        self.client = await EufySocket(self.ws, self.config).open()
        self.decoder = scene_fixtures.SceneDecoder(self.scene)
        self.ledger = Ledger(self.config.data_dir)
        fixtures.standing_deer_may_be_followed(self)

    async def asyncTearDown(self):
        await self.client.close()
        self.tmp.cleanup()

    async def session(self, visible_for=3.0, on_frame=None, world_view_x=.8, world_view_y=None, visible_from=0.0, night=False):
        world_y = None if world_view_y is None else self.scene.voffset + world_view_y * HEIGHT
        detector = WorldDetector(self.decoder, START + world_view_x * WIDTH, visible_for, on_frame, world_y,
                                 visible_from, night)
        follow = FollowController(self.client, self.config)
        with patch("wildlife_tracker.__main__.Decoder", lambda codec: self.decoder), \
             patch("wildlife_tracker.__main__.log"), patch("wildlife_tracker.follow.log"):
            result = await asyncio.wait_for(collect_stream(self.client, self.config, detector=detector,
                                                           duration=10, follow=follow), 30)
        return result, follow

    def assert_stream_clean(self):
        self.assertFalse(self.ws.stream)
        self.assertFalse(Marker(self.config.data_dir).exists())
        self.assertEqual(self.client.extra_commands, frozenset())

    async def test_follows_off_center_deer_then_returns_home(self):
        result, follow = await self.session()
        self.assertEqual(self.ws.directions, [2, 2, 1, 1])  # two right to center, two verified left back
        self.assertEqual(self.scene.offset, START)
        summary = result["follow"]
        self.assertEqual((summary["steps_sent"], summary["offset"], summary["return_verified"]), (4, 0, True))
        self.assertIsNone(summary["uncertain"])
        self.assertFalse(self.ledger.exists())
        self.assertIs(result["control_enabled"], True)
        self.assert_stream_clean()

    async def test_tilts_up_to_mechanical_limit_then_returns_by_moved_steps(self):
        # Deer high on the slope; the camera can tilt up only one step from its start view.
        self.config.tilt_step, self.config.tilt_up_steps = 40 / HEIGHT, 3
        self.scene.top = self.scene.voffset - 40
        result, follow = await self.session(world_view_x=.5, world_view_y=.12)
        self.assertEqual(self.ws.directions, [3, 3, 4])  # up, up (limit: no motion), one verified down
        summary = result["follow"]
        self.assertTrue(summary["up_limit_reached"])
        self.assertIsNone(summary["uncertain"])
        self.assertEqual((summary["tilt_offset"], summary["return_verified"]), (0, True))
        self.assertEqual(self.scene.voffset, 200)
        self.assertFalse(self.ledger.exists())
        self.assert_stream_clean()

    async def test_tilt_stays_off_until_measured(self):
        result, _ = await self.session(world_view_x=.5, world_view_y=.12)
        self.assertEqual(self.ws.directions, [])

    def test_e42_waits_longer_for_a_slow_step(self):
        self.config.device_model = "T8173"
        self.assertEqual(FollowController(self.client, self.config).planner.policy.motion_timeout, 7.0)
        self.config.device_model = "T8170"
        self.assertEqual(FollowController(self.client, self.config).planner.policy.motion_timeout, 3.5)

    def test_only_the_measured_camera_steps_twice_in_a_row(self):
        for model, pair, chain in (("T8170", .5, .65), ("T8173", 0, 0)):
            self.config.device_model = model
            self.config.pan_step = .118
            policy = FollowController(self.client, self.config).planner.policy
            self.assertEqual((policy.burst_spacing, policy.chain_spacing), (pair, chain))

    async def test_paired_step_is_in_the_ledger_before_it_is_sent_and_a_person_stops_it(self):
        self.config.device_model = "T8170"
        fast = {"action": "move", "horizontal": "left", "vertical": "center", "speed": [-.06, 0], "aim": [-.3, 0]}
        still = {"shift": (0, 0), "moving": False}
        for person in (False, True):
            self.ws.directions.clear()
            self.ledger.clear()
            self.client.device_events.clear()
            with patch("wildlife_tracker.follow.log"):
                follow = FollowController(self.client, self.config)
                now = time.monotonic()
                await follow.act(fast, now, still)
                self.assertEqual(self.ledger.read()["pan"], -1)
                if person:
                    self.client.device_events.append((time.monotonic(), "person detected"))
                await follow.act({"action": "none"}, now + .8, still)
            self.assertEqual(self.ws.directions, [1] if person else [1, 1])
            self.assertEqual((self.ledger.read()["pan"], self.ledger.read()["state"]), (-1 if person else -2, "pending"))
            self.assertEqual(follow.steps_sent, 1 if person else 2)

    def test_step_limits_come_from_config(self):
        self.config.max_steps, self.config.max_net_steps = 12, 4
        policy = FollowController(self.client, self.config).planner.policy
        self.assertEqual((policy.max_steps, policy.max_net_steps), (12, 4))

    async def test_night_session_follows_an_animal_that_arrives_late(self):
        # 2026-10-11 02:28: analysis stopped after the first seconds while the stream stayed open.
        self.config.initial_target_seconds = .3
        self.config.night_hold_seconds = 7
        self.config.frame_seconds = 30  # the fake camera sends a single chunk; a real one keeps streaming
        began = time.monotonic()
        result, follow = await self.session(visible_from=1.0, visible_for=4.0, night=True)
        self.assertTrue(result["night"])
        self.assertEqual(self.ws.directions, [2, 2, 1, 1])  # followed, then home, inside the held stream
        self.assertEqual((result["follow"]["offset"], result["follow"]["return_verified"]), (0, True))
        self.assertGreaterEqual(time.monotonic() - began, 6.5)  # stream outlasts the recording
        self.assertFalse(self.ledger.exists())
        self.assert_stream_clean()

    async def test_daylight_session_runs_on_while_the_animal_stays(self):
        # 2026-12-10 15:57: the 30 s daylight cap sent the E42 home while the deer still stood there.
        self.config.session_seconds = 1
        self.config.frame_seconds = 30  # the fake camera sends a single chunk; a real one keeps streaming
        detector = WorldDetector(self.decoder, START + .55 * WIDTH, visible_for=3.0)
        began = time.monotonic()
        with patch("wildlife_tracker.__main__.Decoder", lambda codec: self.decoder), \
             patch("wildlife_tracker.__main__.log"), patch("wildlife_tracker.follow.log"):
            result = await asyncio.wait_for(collect_stream(self.client, self.config, detector=detector,
                                                           follow=FollowController(self.client, self.config)), 30)
        elapsed = time.monotonic() - began
        self.assertGreaterEqual(elapsed, 2.5)  # held past session_seconds while the deer was in view
        self.assertLess(elapsed, 8)            # and ended once it had been gone target_loss_seconds
        self.assertFalse(result["night"])
        self.assert_stream_clean()

    async def test_daylight_session_without_an_animal_keeps_its_cap(self):
        self.config.session_seconds = 1
        self.config.initial_target_seconds = 5
        self.config.frame_seconds = 30
        detector = WorldDetector(self.decoder, START + .55 * WIDTH, visible_for=0)
        began = time.monotonic()
        with patch("wildlife_tracker.__main__.Decoder", lambda codec: self.decoder), \
             patch("wildlife_tracker.__main__.log"), patch("wildlife_tracker.follow.log"):
            await asyncio.wait_for(collect_stream(self.client, self.config, detector=detector,
                                                  follow=FollowController(self.client, self.config)), 30)
        self.assertLess(time.monotonic() - began, 2.5)
        self.assert_stream_clean()

    async def held_session(self, stop_when, night=False, view_x=.8, visible_for=20):
        """A session without fixed duration in which the camera ends its own stream once stop_when() is true."""
        self.config.frame_seconds = 30
        stopped = []
        def on_frame(detector):
            if not stopped and stop_when():
                stopped.append(time.monotonic())
                self.ws.stream = False
                self.ws.incoming.put_nowait(json.dumps({"type": "event", "event": {"source": "device",
                    "serialNumber": "selected123", "event": "livestream stopped"}}))
        detector = WorldDetector(self.decoder, START + view_x * WIDTH, visible_for, on_frame, night=night)
        with patch("wildlife_tracker.__main__.Decoder", lambda codec: self.decoder), \
             patch("wildlife_tracker.__main__.log"), patch("wildlife_tracker.follow.log"):
            result = await asyncio.wait_for(collect_stream(self.client, self.config, detector=detector,
                                                           follow=FollowController(self.client, self.config)), 20)
        self.assertLess(time.monotonic() - stopped[0], 2)  # noticed at once, not after frame_seconds
        self.assertEqual(self.client.last_stream["ended"], "video_stopped")
        self.assertGreater(result["inferences"], 0)
        self.assert_stream_clean()
        return result

    async def test_camera_stopping_while_turned_away_ends_the_session_normally(self):
        self.config.session_seconds = 1
        result = await self.held_session(lambda: (self.ledger.read() or {}).get("state") == "known"
                                         and len(self.ws.directions) == 2)
        self.assertEqual(result["follow"]["uncertain"], "stream_stopped_before_return")
        self.assertIs(result["follow"]["return_verified"], False)
        self.assertEqual(self.ws.directions, [2, 2])  # nothing is sent blind
        self.assertEqual(self.ledger.read()["pan"], 2)
        # The next session starts from this view, and the offset is kept as an estimate.
        with patch("wildlife_tracker.follow.log") as logged:
            resumed = FollowController(self.client, self.config)
        self.assertEqual(resumed.summary()["drift_estimate"], {"pan": 2, "tilt": 0, "interruptions": 1})
        self.assertIn("view_drift_estimated", [c.args[0] for c in logged.call_args_list])

    async def test_camera_stopping_during_the_return_ends_the_session_normally(self):
        # 2026-12-10 16:01, E42: the session was journaled as a TimeoutError without any statistics.
        result = await self.held_session(lambda: 1 in self.ws.directions, visible_for=2.5)
        self.assertEqual(result["follow"]["uncertain"], "stream_stopped_during_return")

    async def test_camera_stopping_early_at_night_is_not_a_failure(self):
        # 2026-12-10 17:23 and 20:32, E42: failed although the camera never turned.
        began = time.monotonic()
        result = await self.held_session(lambda: time.monotonic() - began > .5, night=True, view_x=.55)
        self.assertTrue(result["night"])
        self.assertIsNone(result["follow"]["uncertain"])

    async def test_a_model_timeout_is_still_a_failure(self):
        class Stuck(WorldDetector):
            async def result(self, timeout):
                raise TimeoutError("Model worker deadline")
        with patch("wildlife_tracker.__main__.Decoder", lambda codec: self.decoder), \
             patch("wildlife_tracker.__main__.log"), self.assertRaises(TimeoutError) as caught:
            await collect_stream(self.client, self.config, detector=Stuck(self.decoder, START))
        self.assertNotIsInstance(caught.exception, NoVideo)
        self.assert_stream_clean()

    async def test_night_return_starts_a_fresh_track_and_reports_no_missing_target(self):
        self.config.initial_target_seconds = .3
        self.config.night_hold_seconds = 7
        self.config.frame_seconds = 30
        with patch("wildlife_tracker.__main__.log") as logged, patch("wildlife_tracker.follow.log"), \
             patch("wildlife_tracker.__main__.Decoder", lambda codec: self.decoder):
            await collect_stream(self.client, self.config, duration=3, follow=FollowController(self.client, self.config),
                                 detector=WorldDetector(self.decoder, START + .8 * WIDTH, 3.0, night=True))
        kinds = [c.args[0] for c in logged.call_args_list]
        self.assertIn("target_lost", kinds)
        self.assertNotIn("initial_target_timeout", kinds)

    def test_drift_adds_up_until_home_is_confirmed(self):
        for pan in (-1, -2):
            self.ledger.write(pan, "known")
            with patch("wildlife_tracker.follow.log"):
                FollowController(self.client, self.config)
        drift = Drift(self.config.data_dir)
        self.assertEqual(drift.total(), {"pan": -3, "tilt": 0, "interruptions": 2})
        self.assertEqual(self.ws.directions, [])  # never acted on
        with patch("wildlife_tracker.follow.log"):
            self.assertTrue(asyncio.run(ledger_clear(self.config, confirm=AsyncMock(return_value=True))))
        self.assertEqual(drift.total(), {"pan": 0, "tilt": 0, "interruptions": 0})

    async def test_person_event_just_before_the_wake_counts_after_a_slow_start(self):
        woke = time.monotonic() - 20  # e.g. the model had to be loaded first
        self.client.device_events.append((woke - 1, "person detected"))
        late = FollowController(self.client, self.config)
        late._guard(None)
        self.assertIsNone(late.no_follow)
        right = FollowController(self.client, self.config, since=woke - 5)
        with patch("wildlife_tracker.follow.log"):
            right._guard(None)
        self.assertEqual(right.no_follow, "person_present_native_tracking")

    async def test_centered_deer_needs_no_step(self):
        result, _ = await self.session(world_view_x=.55)
        self.assertEqual(self.ws.directions, [])
        self.assertFalse(self.ledger.exists())
        self.assert_stream_clean()

    async def test_a_box_that_never_moves_never_turns_the_camera(self):
        # 2026-11-30 23:20-23:35, E42 under infrared: fixed boxes scored "animal" 0.4-0.7 at the same
        # spots took four steps away from home, and the failed step checks then locked following.
        self.config.night_hold_seconds = 7
        with patch("wildlife_tracker.__main__.AnimalTracker", AnimalTracker):  # the default policy
            result, _ = await self.session(world_view_x=.72, night=True)
        self.assertEqual(self.ws.directions, [])
        self.assertEqual(result["follow"]["steps_sent"], 0)
        self.assertFalse(self.ledger.exists())
        self.assert_stream_clean()

    async def test_a_deer_standing_still_in_daylight_is_followed(self):
        # 2027-01-01 10:27: two minutes right of the middle, at most 0.80, and never a step.
        with patch("wildlife_tracker.__main__.AnimalTracker", AnimalTracker):
            result, _ = await self.session(world_view_x=.72)
        self.assertEqual(self.ws.directions[:1], [2])
        self.assert_stream_clean()

    async def test_a_walking_deer_is_followed_once_it_has_travelled(self):
        def walk(detector):
            detector.world_x += 6  # ≈0.009 of the width per frame, a slow walk to the right
        with patch("wildlife_tracker.__main__.AnimalTracker", AnimalTracker):
            result, _ = await self.session(world_view_x=.72, on_frame=walk)
        self.assertEqual(self.ws.directions[:1], [2])
        self.assert_stream_clean()

    async def test_person_event_yields_control_to_native_tracking(self):
        self.client.device_events.append((time.monotonic(), "person detected"))
        result, _ = await self.session()
        self.assertEqual(self.ws.directions, [])
        self.assertEqual(result["follow"]["no_follow"], "person_present_native_tracking")
        self.assert_stream_clean()

    async def test_unobserved_step_locks_and_keeps_ledger(self):
        self.scene.mode = "ignore"
        result, _ = await self.session(visible_for=6)
        self.assertEqual(self.ws.directions, [2])
        self.assertEqual(result["follow"]["uncertain"], "step_motion_not_observed")
        self.assertIs(result["follow"]["return_verified"], None)
        self.assertEqual(self.ledger.read()["state"], "uncertain")
        self.assert_stream_clean()
        # The next session starts from wherever the camera points now instead of staying blocked.
        resumed = FollowController(self.client, self.config)
        self.assertIsNone(resumed.uncertain)
        self.assertFalse(self.ledger.exists())
        self.assertEqual(self.client.extra_commands, frozenset({"device.pan_and_tilt"}))

    async def test_unexplained_motion_away_from_start_never_returns(self):
        moved = []
        def native(detector):
            # Once the single step is verified (ledger "known"), the view moves without our command.
            state = (self.ledger.read() or {}).get("state")
            if self.ws.directions == [2] and state == "known" and not moved:
                self.scene.target = START + STEP + 160
                moved.append(True)
        # At 0.68 one step (≈0.119) leaves the deer 0.06 off the middle, so exactly one step precedes the native motion.
        result, _ = await self.session(visible_for=6, on_frame=native, world_view_x=.68)
        self.assertTrue(moved)
        self.assertNotIn(1, self.ws.directions)  # no reverse step from an unknown position
        self.assertEqual(result["follow"]["uncertain"], "unexplained_view_motion_away_from_start")
        self.assertTrue(self.ledger.exists())
        self.assert_stream_clean()

    def test_scene_change_at_the_start_view_does_not_stop_following(self):
        # 2026-12-11 to 12-16: 12 of 15 E42 "unexplained_view_motion" stops were one impossible frame.
        still = {"shift": (0.0, 0.0), "moving": False}
        for away, camera, expected in (
                (0, {**still, "gap": "unresolved", "jump": True}, (None, None)),
                (0, {**still, "gap": "resolved", "jump": True}, (None, None)),
                (0, {**still, "gap": "resolved", "missed": (.1, 0.0)}, ("unexplained_view_motion", None)),
                (1, {**still, "gap": "resolved", "jump": True}, (None, None)),
                (1, {**still, "gap": "unresolved", "jump": True}, (None, "unexplained_view_motion_away_from_start")),
                (1, {**still, "gap": "resolved", "missed": (.1, 0.0)}, (None, "unexplained_view_motion_away_from_start"))):
            follow = FollowController(self.client, self.config)
            follow.planner.ledger["pan"] = away
            follow._guard(camera)
            self.assertEqual((follow.no_follow, follow.uncertain), expected, (away, camera))
            follow.ledger.clear()

    async def test_rejected_step_is_uncertain(self):
        self.ws.reject_pan = True
        result, _ = await self.session()
        self.assertEqual(self.ws.directions, [2])
        self.assertEqual(result["follow"]["uncertain"], "send_failed:CommandRejected")
        self.assertEqual(self.ledger.read()["state"], "uncertain")
        self.assert_stream_clean()

    async def test_ledger_clear_requires_home_confirmation(self):
        self.ledger.write(1, "uncertain")
        with patch("wildlife_tracker.follow.log"):
            self.assertFalse(await ledger_clear(self.config, confirm=AsyncMock(return_value=False)))
            self.assertTrue(self.ledger.exists())
            self.assertTrue(await ledger_clear(self.config, confirm=AsyncMock(return_value=True)))
        self.assertFalse(self.ledger.exists())

    def test_camera_without_a_measured_pan_step_does_not_follow(self):
        self.config.follow = True
        self.config.device_model = "T8173"  # E42: never measured
        self.assertEqual(follow_available(self.client, self.config), "pan_step_unmeasured")
        self.config.pan_step = .1
        self.assertIsNone(follow_available(self.client, self.config))
        with patch("wildlife_tracker.follow.log"):
            controller = FollowController(self.client, self.config)
        self.assertEqual(controller.planner.policy.expected_step, .1)
        self.config.device_model, self.config.pan_step = "T8170", 0
        with patch("wildlife_tracker.follow.log"):
            self.assertEqual(FollowController(self.client, self.config).planner.policy.expected_step, .145)
        for value in ("-0.1", "0.5", "nan"):
            with patch.dict(os.environ, {"WILDLIFE_DEVICE_SERIAL": "selected123", "WILDLIFE_PAN_STEP": value}, clear=True):
                with self.assertRaises(ValueError):
                    Config.from_env()
        with patch.dict(os.environ, {"WILDLIFE_DEVICE_SERIAL": "selected123", "WILDLIFE_PAN_STEP": "0.09"}, clear=True):
            self.assertEqual(Config.from_env().pan_step, .09)

    def test_follow_availability_and_setting(self):
        self.config.device_model = "T8170"
        self.assertEqual(follow_available(self.client, self.config), "disabled")
        self.config.follow = True
        self.assertIsNone(follow_available(self.client, self.config))
        self.client.version = {**self.client.version, "serverVersion": "3.2.0"}
        self.assertEqual(follow_available(self.client, self.config), "unverified_ws_versions")
        for value, expected in (("0", False), ("1", True)):
            with patch.dict(os.environ, {"WILDLIFE_DEVICE_SERIAL": "selected123", "WILDLIFE_FOLLOW": value}, clear=True):
                self.assertIs(Config.from_env().follow, expected)
        with patch.dict(os.environ, {"WILDLIFE_DEVICE_SERIAL": "selected123", "WILDLIFE_FOLLOW": "yes"}, clear=True):
            with self.assertRaises(ValueError):
                Config.from_env()
        with patch.dict(os.environ, {"WILDLIFE_DEVICE_SERIAL": "selected123"}, clear=True):
            self.assertIs(Config.from_env().follow, False)

"""Dead-man's-switch heartbeat: pings only while the link is up, one explicit failure after a long outage."""
import asyncio
import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from wildlife_tracker.core import Config, Marker
from wildlife_tracker.health import Heartbeat

ALIVE = "https://hc-ping.example/secret-check"
FAIL = ALIVE + "/fail"


class FakeClient:
    def __init__(self):
        self.reader_task = asyncio.get_running_loop().create_future()
        self.connected = {"driver.is_connected": True, "driver.is_push_connected": True}

    async def command(self, command):
        return {"connected": self.connected[command]}


class HeartbeatTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Config("ws://fake", "selected123", pathlib.Path(self.tmp.name))
        self.config.heartbeat_url, self.config.heartbeat_fail_url = ALIVE, FAIL
        self.config.heartbeat_seconds, self.config.heartbeat_fail_seconds = .01, 600
        self.calls = []
        self.now = 1000.0

    def tearDown(self):
        self.tmp.cleanup()

    def opener(self, url, timeout):
        self.calls.append(url)
        return 200

    def heartbeat(self, opener=None):
        return Heartbeat(self.config, opener=opener or self.opener, clock=lambda: self.now)

    async def test_pings_while_the_reader_runs_and_stops_with_it(self):
        heartbeat = self.heartbeat()
        client = FakeClient()
        with patch("wildlife_tracker.health.log") as logged:
            task = asyncio.create_task(heartbeat.alive(client))
            await asyncio.sleep(.05)
            client.reader_task.set_result(None)
            await asyncio.wait_for(task, 1)
        self.assertGreaterEqual(self.calls.count(ALIVE), 2)
        self.assertNotIn(FAIL, self.calls)
        self.assertEqual([c.args[0] for c in logged.call_args_list], ["heartbeat_ok"])  # logged once, not per ping
        self.assertNotIn("secret", repr(logged.call_args_list))

    async def test_reports_failure_once_after_the_outage_lasts(self):
        heartbeat = self.heartbeat()
        with patch("wildlife_tracker.health.log"):
            await heartbeat.link_failed()
            self.now += 599
            await heartbeat.link_failed()
            self.assertEqual(self.calls, [])
            self.now += 2
            await heartbeat.link_failed()
            self.now += 300
            await heartbeat.link_failed()
        self.assertEqual(self.calls, [FAIL])

    async def test_recovery_rearms_the_failure_report(self):
        heartbeat = self.heartbeat()
        with patch("wildlife_tracker.health.log") as logged:
            await heartbeat.link_failed()
            self.now += 700
            await heartbeat.link_failed()
            client = FakeClient()
            task = asyncio.create_task(heartbeat.alive(client))
            await asyncio.sleep(.02)
            client.reader_task.set_result(None)
            await task
            self.now += 10
            await heartbeat.link_failed()
            self.now += 700
            await heartbeat.link_failed()
        self.assertEqual(self.calls.count(FAIL), 2)
        self.assertIn("heartbeat_recovered", [c.args[0] for c in logged.call_args_list])

    async def test_monitor_errors_never_raise(self):
        def broken(url, timeout):
            raise OSError("offline")
        heartbeat = self.heartbeat(broken)
        client = FakeClient()
        with patch("wildlife_tracker.health.log") as logged:
            task = asyncio.create_task(heartbeat.alive(client))
            await asyncio.sleep(.03)
            client.reader_task.set_result(None)
            await task
            self.now += 700
            await heartbeat.link_failed()
            await heartbeat.link_failed()  # retried, since the first report did not get through
        kinds = [c.args[0] for c in logged.call_args_list]
        self.assertIn("heartbeat_failed", kinds)
        self.assertNotIn("heartbeat_fail_reported", kinds)

    async def beat(self, heartbeat, client, marker=None, seconds=.05):
        client.reader_task = asyncio.get_running_loop().create_future()
        with patch("wildlife_tracker.health.log") as logged:
            task = asyncio.create_task(heartbeat.alive(client, marker))
            await asyncio.sleep(seconds)
            client.reader_task.set_result(None)
            await task
        return [(c.args[0], c.kwargs.get("reason")) for c in logged.call_args_list]

    async def test_no_alive_ping_while_eufy_cloud_or_push_is_down(self):
        # The bridge process can be up while the account or push channel is down: no event ever arrives.
        for command, reason in (("driver.is_connected", "eufy_cloud_disconnected"),
                                ("driver.is_push_connected", "eufy_push_disconnected")):
            with self.subTest(command):
                self.calls.clear()
                heartbeat, client = self.heartbeat(), FakeClient()
                client.connected[command] = False
                logged = await self.beat(heartbeat, client)
                self.assertEqual(logged.count(("heartbeat_withheld", reason)), 1)
                self.assertEqual(self.calls, [])
                self.now += 601
                await self.beat(heartbeat, client)
                self.assertEqual(self.calls, [FAIL])
                client.connected[command] = True
                self.assertIn(("heartbeat_recovered", None), await self.beat(heartbeat, client))
                self.assertIn(ALIVE, self.calls)

    async def test_stuck_ownership_marker_withholds_the_ping(self):
        marker = Marker(self.config.data_dir)
        marker.write("owned", "token", "selected123")
        heartbeat, client = self.heartbeat(), FakeClient()
        await self.beat(heartbeat, client, marker)
        self.assertIn(ALIVE, self.calls)  # a running session has a marker too
        self.calls.clear()
        heartbeat.stuck_after = -1
        self.assertIn(("heartbeat_withheld", "stream_ownership_stuck"), await self.beat(heartbeat, client, marker))
        self.assertEqual(self.calls, [])

    async def test_failed_ping_is_not_a_recovery(self):
        def broken(url, timeout):
            raise OSError("offline")
        heartbeat = self.heartbeat(broken)
        heartbeat.down_since, heartbeat.fail_sent = self.now, True
        self.assertNotIn(("heartbeat_recovered", None), await self.beat(heartbeat, FakeClient()))
        self.assertEqual((heartbeat.down_since, heartbeat.fail_sent), (1000.0, True))

    async def test_without_a_fail_url_only_the_monitor_timeout_alerts(self):
        self.config.heartbeat_fail_url = ""
        heartbeat = self.heartbeat()
        await heartbeat.link_failed()
        self.now += 10_000
        await heartbeat.link_failed()
        self.assertEqual(self.calls, [])

    def test_urls_must_be_https_and_fail_needs_alive(self):
        base = {"WILDLIFE_DEVICE_SERIAL": "selected123"}
        for env in ({"WILDLIFE_HEARTBEAT_URL": "http://hc-ping.example/x"},
                    {"WILDLIFE_HEARTBEAT_URL": "https://a b"},
                    {"WILDLIFE_HEARTBEAT_FAIL_URL": FAIL}):
            with patch.dict(os.environ, {**base, **env}, clear=True):
                with self.assertRaises(ValueError):
                    Config.from_env()
        with patch.dict(os.environ, {**base, "WILDLIFE_HEARTBEAT_URL": ALIVE, "WILDLIFE_HEARTBEAT_FAIL_URL": FAIL}, clear=True):
            config = Config.from_env()
        self.assertEqual((config.heartbeat_url, config.heartbeat_fail_url), (ALIVE, FAIL))
        with patch.dict(os.environ, base, clear=True):
            self.assertEqual(Config.from_env().heartbeat_url, "")


class RunLoopWiringTests(unittest.IsolatedAsyncioTestCase):
    async def test_service_reports_failures_and_pings_once_connected(self):
        import test_observer as fixtures
        from unittest.mock import AsyncMock, MagicMock
        from wildlife_tracker.__main__ import run
        from wildlife_tracker.core import EufySocket
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        config = Config("ws://fake", "selected123", pathlib.Path(tmp.name))
        config.heartbeat_url, config.warm_model = ALIVE, False
        ws = fixtures.FakeWS()
        client = await EufySocket(ws, config).open()
        self.addAsyncCleanup(client.close)
        attempts = []
        async def connect(_):
            attempts.append(1)
            if len(attempts) == 1:
                raise OSError("bridge down")  # first attempt: the 2026-11-26 failure
            return client
        alive_started = asyncio.Event()
        heartbeat = MagicMock()
        heartbeat.link_failed = AsyncMock()
        async def alive(c, marker):
            self.assertIs(c, client)
            self.assertFalse(marker.exists())
            alive_started.set()
            await asyncio.Event().wait()
        heartbeat.alive = alive
        with patch("wildlife_tracker.__main__.connect", connect), \
             patch("wildlife_tracker.__main__.Heartbeat", return_value=heartbeat), \
             patch("wildlife_tracker.__main__.log"):
            task = asyncio.create_task(run(config, "run"))
            await asyncio.wait_for(alive_started.wait(), 5)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        heartbeat.link_failed.assert_awaited_once()

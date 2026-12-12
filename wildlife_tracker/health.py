"""Dead-man's-switch heartbeat for the service's link to eufy-security-ws.

While the WebSocket reader is alive, the bridge reports its Eufy cloud and push
connections up, and no stream-ownership marker is stuck, GET `WILDLIFE_HEARTBEAT_URL` every
`heartbeat_seconds`. A monitor such as Healthchecks.io alerts when the pings stop,
which also covers a crashed container or a host that is down or offline. Once the
link has failed for `heartbeat_fail_seconds`, GET `WILDLIFE_HEARTBEAT_FAIL_URL`
(optional) once, so the alert does not wait for the monitor's grace period.

2026-11-26 a reboot recreated the bridge without credentials and the service
retried for three days with no one noticing; this is the alarm for that.

URLs are secrets (they let anyone report for this check) and are never logged.
"""
import asyncio
import time
import urllib.request

from .core import log


def _get(url, timeout):
    request = urllib.request.Request(url, headers={"User-Agent": "eufy-wildlife-follow"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status


class Heartbeat:
    def __init__(self, config, opener=_get, clock=time.monotonic):
        self.url = config.heartbeat_url
        self.fail_url = config.heartbeat_fail_url
        self.interval = config.heartbeat_seconds
        self.fail_after = config.heartbeat_fail_seconds
        # Past the longest session plus the late-start watch, a marker is no longer being worked on.
        self.stuck_after = config.late_start_seconds + 300
        self.opener = opener
        self.clock = clock
        self.down_since = None
        self.fail_sent = False

    async def _get(self, url, kind):
        try:
            status = await asyncio.to_thread(self.opener, url, 10)
        except Exception as error:  # never fails the observer
            log("heartbeat_failed", ping=kind, error=type(error).__name__)
            return False
        if not 200 <= status < 300:
            log("heartbeat_failed", ping=kind, status=status)
            return False
        return True

    async def _problem(self, client, marker):
        """Why events may not arrive although the link to the bridge is up, or None.

        Both queries read the bridge's memory; neither contacts a camera.
        """
        for command, name in (("driver.is_connected", "eufy_cloud_disconnected"),
                              ("driver.is_push_connected", "eufy_push_disconnected")):
            try:
                if (await client.command(command)).get("connected") is False:
                    return name
            except Exception:
                return "bridge_not_answering"
        if marker is not None and marker.exists():
            created = (marker.read() or {}).get("created")
            if not isinstance(created, (int, float)) or time.time() - created > self.stuck_after:
                return "stream_ownership_stuck"  # every wake is refused while this lasts
        return None

    async def alive(self, client, marker=None):
        """Ping while this connection works end to end; the caller cancels it when the link drops."""
        first, withheld = True, None
        while not client.reader_task.done():
            problem = await self._problem(client, marker)
            if problem:
                if problem != withheld:
                    log("heartbeat_withheld", reason=problem)
                withheld = problem
                await self.link_failed()
                await asyncio.sleep(min(self.interval, 60))
                continue
            withheld = None
            if await self._get(self.url, "alive"):
                if first:
                    log("heartbeat_ok", interval_seconds=self.interval)
                    first = False
                if self.down_since is not None:
                    log("heartbeat_recovered", down_seconds=round(self.clock() - self.down_since))
                self.down_since = None
                self.fail_sent = False
            await asyncio.sleep(self.interval)

    async def link_failed(self):
        """Called after every failed connection attempt or health check; reports the outage once it has lasted long enough."""
        now = self.clock()
        if self.down_since is None:
            self.down_since = now
        if self.fail_url and not self.fail_sent and now - self.down_since >= self.fail_after:
            self.fail_sent = await self._get(self.fail_url, "fail")
            if self.fail_sent:
                log("heartbeat_fail_reported", down_seconds=round(now - self.down_since))

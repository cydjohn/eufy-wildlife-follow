"""Dead-man's-switch heartbeat for the service's link to eufy-security-ws.

While the WebSocket reader is alive, GET `WILDLIFE_HEARTBEAT_URL` every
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

    async def alive(self, client):
        """Ping while this connection's reader runs; the caller cancels it when the link drops."""
        first = True
        while not client.reader_task.done():
            if await self._get(self.url, "alive") and first:
                log("heartbeat_ok", interval_seconds=self.interval)
                first = False
            if self.down_since is not None:
                log("heartbeat_recovered", down_seconds=round(self.clock() - self.down_since))
            self.down_since = None
            self.fail_sent = False
            await asyncio.sleep(self.interval)

    async def link_failed(self):
        """Called after every failed connection attempt; reports the outage once it has lasted long enough."""
        now = self.clock()
        if self.down_since is None:
            self.down_since = now
        if self.fail_url and not self.fail_sent and now - self.down_since >= self.fail_after:
            self.fail_sent = await self._get(self.fail_url, "fail")
            if self.fail_sent:
                log("heartbeat_fail_reported", down_seconds=round(now - self.down_since))

# eufy-wildlife-follow

When an animal walks past an Eufy SoloCam S340 (or E42), this local service recognizes it and can turn the camera to keep it in view. It runs on your own machine. No cloud AI and no subscription are involved.

- Listens for camera events through [eufy-security-ws](https://github.com/bropat/eufy-security-ws).
- Starts a short live stream and decodes it at 3 FPS.
- Finds animals with [MegaDetector V6](https://github.com/microsoft/CameraTraps), a detector trained on millions of day and infrared camera-trap images.
- Optionally pans the camera toward the animal, checks every step against the video, and returns to where it started.

> **Status: experimental.** The Eufy SoloCam S340 (model `T8170`) has run unattended in one backyard since 2026-10, at night under infrared and in daylight. The SoloCam E42 (`T8173`) is accepted for observation; it follows only after you measure its pan step (see below). Other models are refused. Expect to tune it for your yard.

Not affiliated with Anker or Eufy. The Eufy side uses an unofficial API that can change at any time.

## How it works

```
camera event (motion / pet / radar)
  → start live stream (only if no one else is streaming)
  → FFmpeg 640×360 @ 3 FPS
  → MegaDetector: animal boxes      ─┐
  → whole-frame motion estimate      ├→ tracker: one confirmed target, plus the animals around it
  → moving-region detector          ─┘
  → follow (optional): single steps or short chains, verified by measured view shift
  → target lost → step back to the start view → stop the stream it started
```

**Day and night are handled differently.** The service decides by checking whether the frames are grayscale, which means infrared.

| | Daylight | Night (infrared) |
|---|---|---|
| Session length | 30 s, or while a confirmed animal stays in view, up to 130 s from stream start | held up to 130 s from stream start |
| No animal in the first 12 s | stop | keep watching |
| Animal lost for 8 s | step back, end the session | step back, keep watching |

At night the stream stays open anyway while Eufy records the clip, and stopping it early switched the infrared light off. So the service keeps watching (and following) for the whole recording.

### Following, and how it fails safe

Following is off unless `WILDLIFE_FOLLOW=1`. It also stays off unless the bridge reports the verified versions (server 3.1.0, driver 4.1.0).

- **Pan only, by a measured step.** One S340 pan step moves the image by about 14.5% of its width (median of 91 steps); that value is built in. Any other camera follows only after you measure its step with `ptz-probe` and set `WILDLIFE_PAN_STEP`; until then it logs `follow_mode` as `pan_step_unmeasured` and only observes. Tilt is used only after you measure it with `ptz-probe --axis tilt`.
- **Write before send.** Every step goes into a durable ledger before it is sent. Afterwards, the measured shift of the whole frame must match the expected size and direction. If a frame during the turn cannot be measured, the views before and after it are compared directly; if that gives no clear match either, the step does not count as verified.
- **Limits.** At most 16 forward steps per session, and at most 5 steps away from the start view.
- **People.** A native person event from the camera means no forward steps in that session.
- **Movement alone is not enough.** A track seen only by movement, never by the model (insects, rain), never turns the camera.
- **A box alone is not enough either.** A model box must also have moved (4% of the width, not counting our own pans) before the first step, unless the model scores it 0.85 or more (0.7 in daylight). Under infrared, fixed objects such as stumps or a rain hood's edge can score as "animal", up to about 0.7.
- **Let one tracker drive.** If the camera's own motion tracking turns it during a session, the service stops following for that session. On a camera whose native tracking reacts to animals or rain (the E42 does; the S340 mostly reacts to people), turn native tracking off in the Eufy app. A single frame that seems to jump by more than 20% is treated as a change of picture (infrared, exposure), not as a turn.
- **Failed checks.** If a step does not check out, the position is no longer known, so the session stops sending steps and does not try to return. The next session treats wherever the camera points as its new start. `ptz-ledger-clear` exists for manual recovery.

The service never writes camera settings and never sends `ROTATE360`, presets or calibration. When following is off, it sends no movement commands at all.

## Requirements

| | |
|---|---|
| Camera | Eufy SoloCam S340 (`T8170`), or SoloCam E42 (`T8173`) after measuring its pan step |
| Bridge | eufy-security-ws 3.1.0, logged in with a separate Eufy account that the camera is shared with |
| Host | Docker; 2 CPU cores and about 1.5 GB RAM. It runs at about 120 ms per frame on an Apple M4 Mac mini under OrbStack. Any x86-64 or arm64 Linux host should work. No GPU is needed. |
| Network | The host reaches Eufy's cloud and the camera (P2P) |

## Quick start

```sh
git clone https://github.com/<you>/eufy-wildlife-follow && cd eufy-wildlife-follow
cp .env.example .env            # fill in EUFY_USERNAME / EUFY_PASSWORD
docker compose build
docker compose up -d eufy-security-ws
```

The first login may require a verification code. See the [eufy-security-ws docs](https://bropat.github.io/eufy-security-ws/) and check `docker compose logs eufy-security-ws`.

Then work through these steps with one-off containers (`docker compose run --rm wildlife-follow python -m wildlife_tracker <action>`):

1. **`model-install`**: downloads MegaDetector V6 compact (5.8 MB) from Zenodo, verifies its pinned SHA-256 and class names, and saves it under `data/wildlife/models/`.
2. **`inventory --show-serials`**: lists cameras on the account. Serials are printed only to your terminal. Copy the camera's serial into `WILDLIFE_DEVICE_SERIAL` in `.env`. One container watches one camera; for a second camera run a second service with its own serial and data directory.
3. **`preflight`**: runs read-only checks of the connection, camera identity, versions, settings and stream state.
4. **`trial --seconds 120`**: one supervised session. Close live view in the Eufy app first. Type `START` when it prints `READY`, then walk through the view. It checks the full pipeline and cleans up.
5. Set `WILDLIFE_ENABLED=1` in `.env` and run `docker compose up -d wildlife-follow`.
6. Once a few nights of observation look right, set `WILDLIFE_FOLLOW=1` and recreate the container.

While `WILDLIFE_ENABLED=0`, the `run` action refuses to start. Use one-off `run --rm` containers until step 5.

To be told when it stops working, set `WILDLIFE_HEARTBEAT_URL` to a [Healthchecks.io](https://healthchecks.io) check (period 5 min, grace 10 min). The alert then also fires when the host is down or offline, not only when the bridge fails. Pings are withheld as well while the bridge reports its Eufy cloud or push connection down, or while a stream-ownership marker stays unresolved.

Watch it with `docker compose logs -f wildlife-follow`. Every line is a JSON event, such as `animal_observed`, `follow_step`, `follow_step_measured`, `target_lost` and `session_complete`.

Container logs rotate. Two files in the data directory are kept: `sessions.jsonl` has one line per session (result, follow summary, how the stream started and ended, and the camera's battery and Wi-Fi signal at the time), and `status.jsonl` samples battery, charging, battery temperature and Wi-Fi signal hourly, writing a line only when something changed. Neither contains serials or images.

If the camera ends its stream while the view is turned away, the service cannot return it: the next session starts from that view. The leftover steps add up in `ptz-drift.json` and in each session's `drift_estimate`. It is only an estimate, so nothing turns the camera back automatically; point it home in the Eufy app, then run `ptz-ledger-clear`.

## Commands

| Action | What it does | Talks to the camera? |
|---|---|---|
| `run` | the service (default command) | yes |
| `model-install [--model world]` | download and verify the model | no |
| `model-check` | load the model, time inference on blank frames | no |
| `inventory [--show-serials]` | list devices and supported commands | read-only |
| `preflight` | read-only readiness checks | read-only |
| `capture-events --seconds N` | log redacted events, no streaming | read-only |
| `probe-stream --seconds N` | start and decode a short stream, no inference | streams |
| `trial` / `pilot` | supervised single or few-session acceptance | streams |
| `ptz-probe [--axis pan\|tilt]` | supervised step measurement, one confirmed step at a time | moves |
| `reconcile` | clear a stale stream-ownership marker once the stream is confirmed stopped; never stops a stream itself | read-only |
| `ptz-ledger-clear` | manual follow recovery; also resets the drift estimate | no |
| `replay --path clip.mp4` | run detection and tracking on recorded clips | no |
| `archive-clips --path in --out out` | keep only the animal parts of recordings | no |

`replay` is the main tool for tuning: drop exported recordings into `data/wildlife/clips/` and compare results before and after a change.

## Configuration

All settings live in `.env`; see [`.env.example`](.env.example). The ones you are likely to change:

| Variable | Default | Meaning |
|---|---|---|
| `WILDLIFE_ENABLED` | `0` | must be `1` for the service to run |
| `WILDLIFE_FOLLOW` | `0` | `1` lets it pan the camera |
| `WILDLIFE_MODE` | `observe` | `listen` logs events and never streams |
| `WILDLIFE_SESSION_SECONDS` | `30` | daylight session cap |
| `WILDLIFE_NIGHT_HOLD_SECONDS` | `130` | infrared session hold |
| `WILDLIFE_CONFIDENCE` | `0.1` | detector floor; the tracker decides what counts |
| `WILDLIFE_MIN_BATTERY` | `25` | skip sessions below this battery % |
| `WILDLIFE_MAX_NET_STEPS` | `5` | furthest pan from the start view |
| `WILDLIFE_PAN_STEP` | built in for S340 | measured pan step (fraction of image width) from `ptz-probe`; required to follow with any other model |
| `WILDLIFE_HEARTBEAT_URL` | off | pinged every 5 min while eufy-security-ws and its Eufy connections are up (dead-man's switch, e.g. Healthchecks.io) |
| `WILDLIFE_HEARTBEAT_FAIL_URL` | off | hit once after 10 min without a connection, so the alert does not wait for the grace period |

## Privacy and safety

- Everything runs locally. Camera frames stay in memory and are never written to disk, except by `archive-clips`, which you run on your own recordings.
- Logs redact serials. Device identity is stored only as a hash.
- The service starts a stream only when the camera is idle, and stops only the stream it started. Before each start it writes an ownership marker. If the outcome is ambiguous (no answer, lost connection, restart), the running service uses that marker to stop its own stream and confirm it, rechecking every minute while idle; new sessions wait until then. A stream without a marker is never stopped.
- If a start is acknowledged but no video arrives, the bridge may still deliver the start once the camera connects. The service keeps watching for about two minutes, also across a reconnect or restart, and stops a stream that comes up late.
- The goal is the animal in the middle of the picture. Before every step the service predicts where the animal will be when the step shows and when the next one would, about 3 s later, and takes the pan or tilt step that leaves it closest to the middle, or none. A still animal comes to rest within about two thirds of a step of the middle. One step takes about 3 s to show and verify, so a fast animal still runs ahead of the camera. The S340 therefore need not wait: while the animal is still more than one step off, counting the steps already on their way, it may send further pan and tilt commands from 0.65 s on, each chosen from where the animal is by then (at most two each way, tilts 1 s apart). The whole chain is then verified by the total shift; if a command went missing, the rest of the session uses single steps. On a real S340, four chains of two and four mixed commands 0.7 s apart were all carried out (2027-01-01). Following an animal with chains has only been simulated so far. The E42 was never measured for this and takes single steps.
- With several animals, the largest and clearest one is the target and stays it. Others that fit in one picture with it (at most half the width and height apart) are centred together with it, by the middle of the group; scattered ones are ignored. Another animal counts only after it met the same tests as the target: three frames, and it walked or the model is sure of it.
- If the stream dies while an animal is in view, it is reopened once at once, without the cooldown.
- Streaming uses battery. Sessions are bounded, a cooldown follows each session, and low battery skips sessions.

## Known limitations

- Only the S340 and E42 are accepted, and only the S340 is field-tested. Another pan-and-tilt model needs a code change to accept it and a `ptz-probe` measurement to follow; see `SUPPORTED_MODELS` in [`__main__.py`](wildlife_tracker/__main__.py) and `PAN_STEPS` in [`follow.py`](wildlife_tracker/follow.py).
- MegaDetector says "animal", not which species.
- Small or distant animals at night are sometimes missed. Low-scoring static false boxes are filtered by the tracker, not removed.
- Daytime pan steps measure smaller than at night. The check tolerance is widened to cover this, but the cause is not yet understood.

## Development

```sh
pip install -r requirements-test.txt   # plus ffmpeg on PATH
PYTHONPATH=.:tests python -m unittest discover -s tests -p 'test_*.py'
```

The unit tests mock the model and the WebSocket server, so they need neither a camera nor model weights. `tests/operational_acceptance.py` runs the real model and FFmpeg inside the container, with no camera.

## License and credits

AGPL-3.0; see [LICENSE](LICENSE). This follows from the dependencies below.

- [MegaDetector](https://github.com/microsoft/CameraTraps) V6 (MDV6-yolov10-c, [weights on Zenodo](https://zenodo.org/records/15398270)), from Microsoft AI for Good and the PyTorch-Wildlife team.
- [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0), used to run the detector.
- [eufy-security-ws](https://github.com/bropat/eufy-security-ws) and [eufy-security-client](https://github.com/bropat/eufy-security-client) by bropat.

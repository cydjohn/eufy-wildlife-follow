"""Whole-frame camera-motion estimate between consecutive decoded frames.

Observation only: it tells the tracker when the view itself moved (native
tracking, wind, or a future verified step) and by how much. Runs inside the
session-scoped model worker so the idle parent never loads OpenCV/numpy.
"""
import math

SMALL = (160, 90)  # width, height of the grayscale correlation image


def prepare(frame, width, height):
    import cv2
    import numpy as np
    image = np.frombuffer(frame, dtype=np.uint8).reshape((height, width, 3))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)


def view_shift(before, after):
    """Direct content shift between two sharp, prepared views, or None when the match is not clear.

    Slides the middle of `before` over `after`. Phase correlation cannot do this: for two views one
    whole step (≈0.15) apart its window leaves too little in common. On 27 recorded S340 turns, sampled
    every 0.33–0.6 s, every answer given was right (363 of 377 cases) where the rest stayed None.
    Each entry: template width and height, and how far the best match must stand above the next one.
    The lower template reaches larger vertical shifts (a tilt step may exceed 0.2 of the height).
    """
    import cv2
    import numpy as np
    width, height = SMALL
    views = [cv2.GaussianBlur(v, (0, 0), .8) - cv2.GaussianBlur(v, (0, 0), 4) for v in (before, after)]
    top, bottom = height // 10, height - height // 18  # Eufy's timestamp and logo do not move with the view
    for across, down, margin in ((.5, .5, .1), (.5, .3, .12)):
        x, y = int(width * (1 - across) / 2), int(height * (1 - down) / 2)
        part = views[0][y:int(height * (1 + down) / 2), x:int(width * (1 + across) / 2)]
        scores = cv2.matchTemplate(views[1][top:bottom], part, cv2.TM_CCOEFF_NORMED)
        _, best, _, (px, py) = cv2.minMaxLoc(scores)
        others = scores.copy()
        others[max(0, py - 6):py + 7, max(0, px - 6):px + 7] = -1
        if np.isfinite(best) and best - float(others.max()) >= margin:
            return (px - x) / width, (py + top - y) / height
    return None


class CameraMotion:
    """Phase correlation; shift is content displacement in normalized image units.

    Positive dx means scene content moved right in the image (the view turned
    left). A weak correlation peak (low texture, night, large scene change)
    reports shift=None/moving=None: unknown is never reported as still.

    An unknown frame hides whatever the view did meanwhile. 2026-12-12 to 12-18 that locked following
    in 8 of the 9 E42 sessions that lost it. So the first still frame afterwards is compared directly with the
    last still one, and what the known frames did not add up to is reported as `missed`, already
    included in `shift`. `gap` is "resolved" or "unresolved" on that frame and None on all others.
    `jump` marks a gap holding a correlation too large to be a turn (see maximum_shift).
    """
    def __init__(self, minimum_response=.2, moving_threshold=.02, maximum_shift=.2):
        """maximum_shift: a larger shift between two frames is a wrong peak, not a turn.

        Real steps reach 0.17 in all. 2026-12-11 to 12-16 twelve E42 sessions stopped following on one frame
        of 0.22–0.50, mostly 79 s after the wake, with a still view right after it.
        """
        if not 0 < minimum_response < 1 or not 0 < moving_threshold < .5:
            raise ValueError("Invalid camera-motion thresholds")
        self.minimum_response = minimum_response
        self.moving_threshold = moving_threshold
        self.maximum_shift = maximum_shift
        self.previous = None
        self.window = None
        self.anchor = None       # the last view known to be still
        self.known = [0.0, 0.0]  # shifts measured since then
        self.unknown = self.jump = False

    def update(self, small):
        result = self._correlate(small)
        result.update(missed=None, gap=None, jump=False)
        if result["shift"] is None:
            self.unknown = True
            self.jump = result.pop("too_large", False) or self.jump
            return result
        self.known = [a + b for a, b in zip(self.known, result["shift"])]
        if result["moving"]:
            return result
        if self.unknown and self.anchor is not None:
            direct = view_shift(self.anchor, small)
            result.update(gap="unresolved" if direct is None else "resolved", jump=self.jump)
            if direct is not None:
                missed = tuple(round(a - b, 4) for a, b in zip(direct, self.known))
                if max(abs(v) for v in missed) >= self.moving_threshold:  # less is the matching's own error
                    result["missed"] = missed
                    result["shift"] = tuple(round(a + b, 4) for a, b in zip(result["shift"], missed))
        self.anchor, self.known, self.unknown, self.jump = small, [0.0, 0.0], False, False
        return result

    def _correlate(self, small):
        import cv2
        if self.window is None:
            self.window = cv2.createHanningWindow(SMALL, cv2.CV_32F)
        previous, self.previous = self.previous, small
        if previous is None:
            return {"shift": None, "response": None, "moving": None}
        # Copies: for this image size OpenCV applies the window to its inputs in place. Without them every
        # frame was windowed once more as `previous`, which left large turns too little picture to match.
        (dx, dy), response = cv2.phaseCorrelate(previous.copy(), small.copy(), self.window)
        if not all(math.isfinite(v) for v in (dx, dy, response)) or response < self.minimum_response:
            return {"shift": None, "response": round(response, 3) if math.isfinite(response) else None, "moving": None}
        shift = (round(dx / SMALL[0], 4), round(dy / SMALL[1], 4))
        if max(abs(shift[0]), abs(shift[1])) > self.maximum_shift:
            return {"shift": None, "response": round(response, 3), "moving": None, "too_large": True}
        return {"shift": shift, "response": round(response, 3),
                "moving": max(abs(shift[0]), abs(shift[1])) >= self.moving_threshold}


MOTION_LABEL = "motion"
MOTION_SCORE = .35  # starts a track (≥0.3) but cannot turn the camera on score alone (<0.4)


def is_grayscale(frame, width, height):
    """Infrared night frames carry no colour; used to hold the stream through Eufy's recording.

    Mean |B-G|+|G-R| on recorded S340 clips: infrared 0–6 (encoder chroma offset), daylight 40–51.
    """
    import numpy as np
    image = np.frombuffer(frame, dtype=np.uint8).reshape((height, width, 3))[::8, ::8].astype(np.int16)
    return float(np.abs(image[..., 0] - image[..., 1]).mean() + np.abs(image[..., 1] - image[..., 2]).mean()) < 15


class MotionBlobs:
    """Moving regions in a still view (background subtraction): class-agnostic animal evidence.

    Recorded S340 night footage: a small deer in infrared was invisible to the model
    but a continuous moving blob. The top band holds Eufy's changing timestamp and
    is ignored. The background is re-learned whenever the view itself moves, and a
    frame whose foreground is mostly the whole picture (IR switch, exposure jump)
    yields nothing.
    """
    def __init__(self, ignore_top=.07, min_area=.0004, max_area=.25, max_foreground=.2, settle_frames=3):
        self.ignore_top = ignore_top
        self.min_area = min_area
        self.max_area = max_area
        self.max_foreground = max_foreground
        self.settle_frames = settle_frames
        self.reset()

    def reset(self):
        self.subtractor = None
        self.seen = 0

    def update(self, frame, width, height, camera=None):
        import cv2
        import numpy as np
        shift = (camera or {}).get("shift")
        if (camera or {}).get("moving") or (shift is not None and max(abs(shift[0]), abs(shift[1])) > .004):
            self.reset()  # A moved view invalidates the learned background.
        if self.subtractor is None:
            self.subtractor = cv2.createBackgroundSubtractorMOG2(history=30, varThreshold=25, detectShadows=False)
            self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        image = np.frombuffer(frame, dtype=np.uint8).reshape((height, width, 3))
        gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        mask = self.subtractor.apply(gray)
        self.seen += 1
        if self.seen <= self.settle_frames:
            return []
        mask[: int(height * self.ignore_top)] = 0
        if mask.mean() / 255 > self.max_foreground:
            return []
        mask = cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel), self.kernel, iterations=2)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        blobs = []
        for i in range(1, count):
            area = stats[i, cv2.CC_STAT_AREA] / (width * height)
            if self.min_area <= area <= self.max_area:
                blobs.append({"label": MOTION_LABEL, "score": MOTION_SCORE, "area": round(area, 4),
                              "center": [round(centroids[i][0] / width, 3), round(centroids[i][1] / height, 3)]})
        return sorted(blobs, key=lambda b: -b["area"])[:3]

"""Local, silent video analysis using MediaPipe's CPU Face Landmarker.

All times are in seconds on the original video's timeline. Rectangles are
[left, top, width, height] in normalized image coordinates. Quality is an
image-visibility heuristic. Activity means changes in mouth shape only.
"""
from concurrent.futures import CancelledError
import math
from pathlib import Path
import time

import numpy as np
from face_motion import measure as face_measurements


# Closed contours, ordered left-to-right along the top, then back along the bottom.
OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405,
         314, 17, 84, 181, 91, 146]
INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402,
         317, 14, 87, 178, 88, 95]
MODEL = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


def _clamp(value):
    return max(0., min(float(value), 1.))


def _distance(vec):
    return math.hypot(*vec)


def _unit_points(points, size):
    return np.clip(points / size, 0., 1.).round(5).tolist()


def _rect(center, extent, size):
    extent = np.minimum(extent, size)
    origin = np.clip(center - extent / 2, 0, size - extent)
    return np.round(np.r_[origin / size, extent / size], 6).tolist()


def _visibility(bgr, points, mouth_px, size):
    """Visibility from scale, detail, contrast, head angle and frame edges."""
    import cv2

    lips = points[OUTER]
    lo = lips.min(axis=0) - .12 * mouth_px
    hi = lips.max(axis=0) + .12 * mouth_px
    a, b = np.clip(lo, 0, size).astype(int)
    c, d = np.clip(np.ceil(hi), 0, size).astype(int)
    if c - a < 5 or d - b < 3:
        return 0.
    cropped = cv2.cvtColor(bgr[b:d, a:c], cv2.COLOR_BGR2GRAY)
    patch = cv2.resize(cropped, (66, 36), interpolation=cv2.INTER_AREA)
    detail = cv2.Laplacian(patch, cv2.CV_32F).std()
    definition = _clamp((detail - 1.) / 12.)
    contrast = _clamp((patch.std() - 3.) / 23.)
    resolution = _clamp((mouth_px - 8.) / 57.)
    # Nose displacement along the eye-to-eye axis is a proxy for side views.
    eyes = points[263] - points[33]
    offset = abs((points[1] - points[33]) @ eyes / max(eyes @ eyes, 1.) - .5)
    frontal = 1. - _clamp((offset - .10) / .37)
    margin = _clamp(np.prod([c - a, d - b]) / np.prod(hi - lo))
    score = (.46 * resolution + .28 * contrast + .26 * definition)
    return round(_clamp(score * (.28 + .72 * frontal) * margin), 3)


def _empty(t):
    return dict(t=round(float(t), 5), found=False, face=[], roi=[], lips=[],
                inner=[], anchors=[], center=[], open=0., motion=0., quality=0.,
                mouth_px=0., span=0.)


class LipTracker:
    """Follow the nearest face to a clicked point, or the largest at startup.

    Follows position and scale only. Does not infer a person's identity.
    Use one tracker per continuous video, with increasing timestamps.
    """

    def __init__(self, target=None, model_path=None, max_faces=4):
        self.target = None if target is None else np.asarray(target, dtype=float)
        if self.target is not None and (self.target.shape != (2,) or
                not np.all((self.target >= 0.) & (self.target <= 1.))):
            raise ValueError("Choose a point on a face inside the video.")
        model = Path(model_path) if model_path else MODEL
        if not model.is_file():
            raise FileNotFoundError(f"Face tracking model not found: {model.name}")
        import mediapipe as mp

        self._mp = mp
        vision = mp.tasks.vision
        # A buffer avoids non-ASCII path issues on Windows.
        opts = dict(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
            min_face_detection_confidence=.42,
            min_face_presence_confidence=.50,
            min_tracking_confidence=.46,
        )
        # The multi-face finder picks a subject. Single-face video mode then
        # reuses the previous detection and applies MediaPipe temporal filtering.
        self._finder = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(**opts, num_faces=int(max_faces),
                                         running_mode=vision.RunningMode.IMAGE))
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(**opts, num_faces=1,
                                         running_mode=vision.RunningMode.VIDEO))
        self._ms = -1
        self._last_face = None
        self._last_shape = None
        self._zoom = None
        self._window = None
        self._search_after = -1.
        self._reference_image = self._reference_face = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._finder is not None:
            self._finder.close()
            self._finder = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def _locate(self, faces, size, t, offset, extent):
        candidates = []
        for face in faces:
            p = np.array([(landmark.x, landmark.y) for landmark in face]) * extent + offset
            if len(p) < 468 or not np.isfinite(p).all():
                continue
            lo, hi = p.min(axis=0), p.max(axis=0)
            center, face_size = (lo + hi) * .5, hi - lo
            span = _distance(face_size)
            mouth = (p[13] + p[14]) * .5
            if min(face_size) < 15 or np.any(mouth <= 0) or np.any(mouth >= size):
                continue
            if _distance(p[291] - p[61]) < 5:
                continue
            score = -np.prod(face_size)
            if self._last_face is not None:
                prev, scale, last_t = self._last_face
                displacement = _distance(center - prev) / scale
                scale_delta = abs(math.log(span / scale))
                score = displacement + .35 * scale_delta
                # Avoid jumping to another participant during short occlusions.
                if (self.target is not None or t - last_t < .65):
                    if displacement > .38 + min(.33, t - last_t) or scale_delta > .89:
                        continue
            elif self.target is not None:
                delta = (self.target * size - center) / face_size
                if np.max(np.abs(delta)) > .76:
                    continue
                score = _distance(delta)
            candidates.append((score, p, center, face_size, span))
        if not candidates:
            return None
        _, p, center, face_size, span = min(candidates, key=lambda item: item[0])
        self._last_face = center, span, t
        return p, _rect(center, face_size, size)

    @staticmethod
    def _bounds(center, side, size):
        extent = np.minimum(round(side), size).astype(int)
        origin = np.clip(np.round(center - extent * .5), 0, size - extent).astype(int)
        return origin, extent

    def _detect(self, bgr, size, t, bounds, video=False):
        import cv2

        offset, extent = bounds
        x, y = offset
        w, h = extent
        small = bgr[y:y+h, x:x+w]
        if max(h, w) > 1024:
            factor = 1024 / max(h, w)
            small = cv2.resize(small, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        if video:
            self._ms = max(self._ms + 1, int(round(t * 1000)))
            result = self._landmarker.detect_for_video(image, self._ms)
        else:
            result = self._finder.detect(image)
        return self._locate(result.face_landmarks, size, t, offset, extent)

    def _track(self, bgr, size, t):
        if self._last_face:
            center, span, _ = self._last_face
            if self._window is not None:
                origin, extent = self._window
                drift = np.abs(center - origin - extent * .5)
                can_shift = extent < size
                if np.any(can_shift & ((drift > .15 * extent) |
                          (extent > 3 * span) | (extent < 1.1 * span))):
                    self._window = None
            if self._window is None:
                self._window = self._bounds(center, 1.65 * span, size)
            chosen = self._detect(bgr, size, t, self._window, video=True)
            if chosen is not None:
                return chosen
            self._window = None

        full = self._bounds(size * .5, max(size), size)
        chosen = self._detect(bgr, size, t, full)
        if chosen is not None or t < self._search_after:
            return chosen
        # Wide shots can make faces too small for the initial short-range
        # detector. Retry in overlapping regions only when the search fails.
        self._search_after = t + .28
        if self.target is not None:
            centers = [self.target * size]
        else:
            centers = [size * .5, size * .24, size * .76]
        side = min(size) * .78
        for center in centers:
            chosen = self._detect(bgr, size, t, self._bounds(center, side, size))
            if chosen is not None:
                return chosen
        return None

    def process(self, bgr, t):
        """Analyze one OpenCV BGR uint8 video frame."""
        import cv2

        t = float(t)
        h, w = bgr.shape[:2]
        size = np.array([w, h], dtype=float)
        # Temporal filters can drift when the video repeats a still. Compare
        # against the last distinct image so slow changes can accumulate.
        thumb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
                           (128, 96), interpolation=cv2.INTER_AREA)
        # Keep the model's internal clock and crop updates in sync even when
        # isolated duplicate frames appear in otherwise continuous speech.
        chosen = self._track(bgr, size, t)
        repeated = False
        if chosen is not None and self._reference_face is not None:
            diff = cv2.absdiff(thumb, self._reference_image)
            repeated = diff.max() <= 3 and diff.mean() < .04
        if repeated:
            chosen = self._reference_face
        else:
            self._reference_image, self._reference_face = thumb, chosen
        if chosen is None:
            self._last_shape = self._zoom = None
            return _empty(t)
        p, face = chosen
        across = p[291] - p[61]
        width = _distance(across)
        vertical = np.array([-across[1], across[0]]) / width
        # Inner gap measured perpendicular to the lip line, independent of roll.
        gaps = (p[[87, 14, 317]] - p[[82, 13, 312]]) @ vertical
        opening = _clamp(float(gaps @ [.25, .50, .25]) / width)
        cheeks = max(_distance(p[454] - p[234]), 1.)
        span = _clamp(width / cheeks)
        outer_height = _clamp((p[17] - p[0]) @ vertical / cheeks)
        shape = np.array([opening, 1.15 * span, .75 * outer_height])
        movement = 0.
        if self._last_shape is not None:
            last_t, previous = self._last_shape
            if 0 < t - last_t <= .4:
                speed = float(np.linalg.norm(shape - previous)) / max(.035, t - last_t)
                movement = _clamp((speed - .055) / 1.8)
        self._last_shape = t, shape
        # Smooth the zoom (not the lip points) to avoid pumping while speaking.
        zoom = max(.63 * cheeks, width * 1.48, np.ptp(p[OUTER, 1]) * 2.2)
        self._zoom = zoom if self._zoom is None else .76 * self._zoom + .24 * zoom
        zoom = max(self._zoom, 1.30 * width)
        center = (p[13] + p[14]) * .5
        roi = _rect(center, np.array([zoom, zoom * .625]), size)
        # Eyes, tip of nose and mouth corners, in viewer left-to-right order.
        anchors = np.vstack(((p[33] + p[133]) * .5, (p[263] + p[362]) * .5,
                             p[1], p[61], p[291]))
        return dict(t=round(t, 5), found=True, face=face, roi=roi,
                    faceMotion=face_measurements(p, w, h),
                    lips=_unit_points(p[OUTER], size), inner=_unit_points(p[INNER], size),
                    anchors=_unit_points(anchors, size), center=_unit_points(center, size),
                    mouth_px=round(width, 1),
                    open=round(opening, 4), span=round(span, 4),
                    motion=round(movement, 4), quality=_visibility(bgr, p, width, size))


def activity_segments(frames, start, end):
    """Group sustained mouth movement into non-overlapping review intervals."""
    groups = []
    last_gap = -1.
    for item in frames:
        t = item["t"]
        if not item["found"]:
            last_gap = t
            continue
        if item["motion"] < .135:
            continue
        if (not groups or t - groups[-1][-1] > .42 or
                (last_gap > groups[-1][-1] and t - groups[-1][-1] > .30)):
            groups.append([])
        groups[-1].append(t)
    return [dict(start=round(max(start, g[0] - .15), 4),
                 end=round(min(end, g[-1] + .15), 4))
            for g in groups if len(g) >= 2 and g[-1] - g[0] >= .055
            and not (g[0] < start+.09 and g[-1] < start+.25)]


def analyze_video(path, target=None, sample_fps=15, progress=None, cancel=None,
                  model_path=None, start=0., end=None, on_frame=None):
    """Decode locally, sample in timeline order and return JSON-safe measurements.

    progress(fraction) is throttled. cancel() returning True raises CancelledError.
    on_frame(measurements, bgr) may consume an aligned crop without re-decoding.
    """
    import cv2

    if not Path(path).is_file():
        raise FileNotFoundError("Video file not found.")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open this video. Try an H.264 MP4 file.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not 0.1 <= fps <= 1000.:
            fps = 25.
        rate = min(fps, float(sample_fps)) if sample_fps is not None else fps
        if not .1 <= rate <= 1000.:
            raise ValueError("Invalid sample frame rate.")
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = count / fps if 0 < count < 1e10 else 0.
        start = max(0., float(start))
        stop = float(end) if end is not None else math.inf
        if stop <= start:
            raise ValueError("The end time must be after the start time.")
        expected = min(duration or math.inf, stop) - start
        index = int(start * fps)
        if index and not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            index = 0
        frames = []
        previous = -1.
        last_update = 0.
        next_t = start
        if progress:
            progress(0.)
        with LipTracker(target=target, model_path=model_path) as tracker:
            while cap.grab():
                if cancel and cancel():
                    raise CancelledError("Analysis cancelled.")
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.
                if not math.isfinite(t) or t <= previous or (index and t <= 0):
                    t = max(index / fps, previous + 1 / fps)
                previous = t
                index += 1
                if t + 1e-7 >= stop:
                    break
                if t + 1e-7 < start or t + .5 / fps + 1e-7 < next_t:
                    continue
                ok, bgr = cap.retrieve()
                if not ok:
                    continue
                height, width = bgr.shape[:2]
                info = tracker.process(bgr, t)
                frames.append(info)
                if on_frame:
                    on_frame(info, bgr)
                # Snap to a fixed sampling grid to avoid accumulating drift.
                next_t += (1 + max(0, math.floor((t - next_t) * rate))) / rate
                if progress and expected > 0 and time.monotonic() - last_update > .12:
                    progress(min(.999, (t - start) / expected))
                    last_update = time.monotonic()
        if not frames:
            raise ValueError("No readable frames in the selected time range.")
        available_end = min(stop, previous + 1 / fps)
        duration = max(duration, available_end) if end is not None else available_end
        if progress:
            progress(1.)
        return dict(width=width, height=height, fps=round(fps, 6),
                    sample_fps=round(rate, 6), duration=round(duration, 5),
                    start=start, end=round(available_end, 5), frames=frames,
                    segments=activity_segments(frames, start, available_end))
    finally:
        cap.release()

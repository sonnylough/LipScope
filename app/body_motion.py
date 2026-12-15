"""Sparse 2D pose and wrist-linked hand tracking for one selected speaker.

Coordinates are fractions of the original frame. Screen left and right refer to
the shoulder a wrist belongs to, even if the hand moves across the torso.
Angles describe projections in the image, not 3D anatomy or intent.
"""
from contextlib import suppress
from math import atan2, degrees, hypot
from statistics import median

import cv2
import numpy as np


_PERIOD = .16  # Every fourth frame at 25 fps.


def _patch(image, origin, corner, limit):
    """Keep crop coordinates in pixels while resizing the inference image."""
    h, w = image.shape[:2]
    low = np.maximum(np.floor(origin).astype(int), 0)
    high = np.minimum(np.ceil(corner).astype(int), [w, h])
    extent = high - low
    x, y = low
    roi = image[y:high[1], x:high[0]]
    scale = limit / max(extent)
    if scale < 1:
        roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(roi, cv2.COLOR_BGR2RGB), low, extent


def _screen(points, size):
    return (points / size).round(5).tolist()


class BodyTracker:
    """Use bundled CPU models only. Missing pose data does not block reading."""

    def __init__(self):
        self._pose = self._hands = None
        self._next = -1.
        self._trail = {}
        self._can_pose = self._can_hands = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        for model in (self._pose, self._hands):
            if model is not None:
                with suppress(RuntimeError, ValueError):
                    model.close()
        self._pose = self._hands = None
        self._trail.clear()

    def measure(self, image, f):
        if not f["found"]:
            self._trail.clear()
            self._next = -1.
            return None
        t = f["t"]
        if not self._can_pose or t < self._next - .0001:
            return None
        self._next = t + _PERIOD
        h, w = image.shape[:2]
        size = np.array([w, h])
        x, y, fw, fh = np.asarray(f["face"]) * [w, h, w, h]
        face = np.array([x + fw / 2, y + fh / 2])
        if fh < 20 or h - face[1] < .57 * fh:
            self._trail.clear()
            return None
        # In close shots, limit neighboring faces in the single-person pose
        # detector. Allow room for outstretched arms in wider views.
        radius = min(4.7 * fh, max(2.6 * fh, h - 2.65 * fh))
        rgb, low, extent = _patch(image, face - [radius, 2.2 * fh],
                                   face + [radius, 6.6 * fh], 640)
        try:
            if self._pose is None:
                from mediapipe.python.solutions.pose import Pose
                # Full is bundled with MediaPipe. Lite and heavy require downloads.
                self._pose = Pose(static_image_mode=True, model_complexity=1,
                                  min_detection_confidence=.55)
            pose = self._pose.process(rgb).pose_landmarks
        except (ImportError, OSError, ValueError, RuntimeError, AttributeError):
            self._can_pose = False
            self._trail.clear()
            return None
        result = None
        if pose is not None:
            result = self._match(image, f, pose.landmark, size, low, extent, face, fh)
        if not result:
            self._trail.clear()
        return result

    def _match(self, image, f, landmarks, size, low, extent, face, fh):
        p = low + extent * np.array([(k.x, k.y) for k in landmarks])

        def visible(i, cutoff=.70):
            return (landmarks[i].visibility >= cutoff and
                    np.all((p[i] > 0) & (p[i] < size)))

        # Pose has its own detector. Reject another person's body even if they
        # dominate the crop. The face tracker gives two eyes and a nose tip.
        if not visible(0) or not (visible(11) or visible(12)):
            return None
        anchors = f.get("anchors")
        if anchors is not None and len(anchors) >= 3:
            eyes = p[sorted((2, 5), key=lambda i: p[i, 0])]
            error = np.linalg.norm(np.vstack([eyes, p[0]]) - np.array(anchors[:3]) * size,
                                   axis=1)
            if not np.isfinite(error).all() or max(error) > .31 * fh or error.mean() > .21 * fh:
                return None
        elif hypot(*(p[0] - face)) > .37 * fh:
            return None
        sides = sorted((11, 12), key=lambda i: p[i, 0])
        shoulders = p[sides]
        mid = shoulders.mean(axis=0)
        dx, dy = shoulders[1] - shoulders[0]
        span = hypot(dx, dy)
        tilt = degrees(atan2(dy, dx))
        if (not .90 * fh < span < 3.85 * fh or abs(tilt) > 48 or
                abs(mid[0] - face[0]) > .65 * span or not .38 * fh < mid[1] - face[1] < 2 * fh):
            return None

        both = visible(11) and visible(12)
        hips = torso = height = None
        if both and visible(23, .75) and visible(24, .75):
            hip_pts = p[[i + 12 for i in sides]]
            delta = hip_pts.mean(axis=0) - mid
            if (.56 * span < delta[1] < 2.55 * span and abs(delta[0]) < span and
                    .22 * span < hip_pts[1, 0] - hip_pts[0, 0] < 1.45 * span):
                hips = _screen(hip_pts, size)
                height = round(float(delta[1]), 1)
                torso = round(degrees(atan2(-delta[0], delta[1])), 1)

        # Only consider hands that can be linked through a visible arm. The
        # detailed hand model independently locates the wrist in the same crop.
        arms = {}
        for side, i in zip(("left", "right"), sides):
            if (visible(i) and visible(i + 2, .58) and visible(i + 4, .70) and
                    all(.12 * span < hypot(*(p[j + 2] - p[j])) < 1.48 * span
                        for j in (i, i + 2))):
                arms[side] = (p[i], p[i + 2], p[i + 4])
        hands = self._linked_hands(image, f["t"], size, span, arms, both)
        self._trail = {h["side"]: self._trail[h["side"]] for h in hands}
        if not both and not hands:
            return None
        return dict(shoulderTilt=round(tilt, 1) if both else None, torsoTilt=torso,
                    spanPx=round(span, 1) if both else None, heightPx=height, hips=hips,
                    shoulders=_screen(shoulders, size) if both else None, hands=hands)

    def _linked_hands(self, image, t, size, span, arms, both):
        if not arms or not self._can_hands:
            return []
        wrists = np.array([v[2] for v in arms.values()])
        rgb, low, extent = _patch(image, wrists.min(axis=0) - .83 * span,
                                   wrists.max(axis=0) + .83 * span, 768)
        try:
            if self._hands is None:
                from mediapipe.python.solutions.hands import Hands
                self._hands = Hands(static_image_mode=True, model_complexity=1,
                                    max_num_hands=2, min_detection_confidence=.58)
            detections = self._hands.process(rgb).multi_hand_landmarks or []
        except (ImportError, OSError, ValueError, RuntimeError, AttributeError):
            self._can_hands = False
            return []
        matches = {}
        for h in detections:
            pts = low + extent * np.array([(k.x, k.y) for k in h.landmark])
            if not np.all((pts >= 0) & (pts < size)):
                continue
            if not .07 * span < hypot(*(pts[9] - pts[0])) < .52 * span:
                continue
            pairs = sorted((hypot(*(wrist - pts[0])) / span, side)
                           for side, (_, _, wrist) in arms.items())
            distance, side = pairs[0]
            if distance > .25 or (len(pairs) > 1 and pairs[1][0] - distance < .10):
                continue  # Too far away, or ambiguous crossing.
            if side not in matches or distance < matches[side][0]:
                matches[side] = distance, pts
        hands = []
        for side, (_, pts) in matches.items():
            history = self._trail.setdefault(side, [])
            shoulder, elbow, _ = arms[side]
            pos = pts[0] - shoulder
            speed = speed_px = None
            if history:
                last, start, width, paired = history[-1]
                dt = t - last
                step = hypot(*(pos - start))
                if 0 < dt <= .21 and step < 1.35 * span and .76 < span / width < 1.32:
                    speed_px = round(step / dt, 1)
                    if both and paired:
                        speed = round(step / (dt * span), 2)
                else:
                    history.clear()
            history.append((t, pos, span, both))
            while t - history[0][0] > 1.:
                history.pop(0)
            path = [shoulder + v for _, v, _, _ in history]
            points = _screen(pts, size)
            hands.append(dict(side=side, wrist=points[0], shoulder=_screen(shoulder, size),
                              elbow=_screen(elbow, size),
                              points=points, trail=_screen(np.clip(path, 0, size), size),
                              offsetPx=pos.round(1).tolist(),
                              armPx=round(hypot(*(shoulder - elbow)), 1),
                              speed=speed, speedPx=speed_px))
        return hands


def _event(times, kind, title, detail):
    return dict(kind=kind, start=times[0], end=times[-1], t=times[-1],
                title=title, detail=detail)


def _posture(times, samples):
    """Require sustained motion. Compare two-sample means at the endpoints."""
    if len(times) < 4 or any(s["spanPx"] is None for s in samples):
        return
    widths = [s["spanPx"] for s in samples]
    if max(widths) > 1.18 * min(widths):
        return
    dt = times[-1] - times[0]
    for key, kind, title in (("shoulderTilt", "shoulders", "Shoulder line tilted"),
                             ("torsoTilt", "torso", "Torso angle changed")):
        values = [s[key] for s in samples]
        if None in values:
            continue
        a, b = median(values[:2]), median(values[-2:])
        if abs(b - a) < 7. or max(abs(x-y) for x, y in zip(values, values[1:])) > 17:
            continue
        yield kind, abs(b-a), _event(
            times, kind, title,
            f"From {a:+.1f}° to {b:+.1f}° over {dt:.2f} s, averaging the first "
            "and last two samples.")

    heights = [s["heightPx"] for s in samples]
    if None in heights or max(widths) > 1.08 * min(widths):
        return
    # Restrict vertical comparisons to roughly upright views with stable scale.
    if any(abs(s["torsoTilt"]) > 12 or abs(s["shoulderTilt"]) > 14 for s in samples):
        return
    lift = median(heights[-2:]) - median(heights[:2])
    ratio = lift / median(widths)
    if .09 < abs(ratio) < .36:
        yield "lift", abs(ratio), _event(
            times, "shoulders", "Shoulders rose" if lift > 0 else "Shoulders lowered",
            f"Relative to the hips, the shoulder midpoint shifted {abs(lift):.0f} px "
            f"({abs(ratio):.0%} of shoulder width) over {dt:.2f} s.")


def _wrists(times, samples):
    for side in ("left", "right"):
        trace = [next((h for h in s["hands"] if h["side"] == side), None)
                 for s in samples]
        if None in trace or any(h["speedPx"] is None for h in trace[1:]):
            continue
        path = [h["offsetPx"] for h in trace]
        dx, dy = (b-a for a, b in zip(path[0], path[-1]))
        displacement = hypot(dx, dy)
        steps = [hypot(x-u, y-v) for (x, y), (u, v) in zip(path, path[1:])]
        length = sum(steps)
        if (displacement < max(9., .19 * median(h["armPx"] for h in trace)) or
                displacement < .48 * length or max(steps) > .9 * length):
            continue
        if abs(dx) > abs(dy):
            direction = "right" if dx > 0 else "left"
        else:
            direction = "down" if dy > 0 else "up"
        dt = times[-1] - times[0]
        yield side, displacement, _event(
            times, "hands", f"Screen-{side} wrist moved {direction}",
            f"Relative to its shoulder, the wrist traveled {length:.0f} px in "
            f"{dt:.2f} s ({length/dt:.0f} px/s). Net shift {displacement:.0f} px.")


def summarize(frames):
    """Pick distinct, locally strongest events without spanning lost detections."""
    window, candidates = [], {}
    for f in frames:
        if not f["found"]:
            window.clear()
            continue
        sample = f.get("bodyMotion")
        if not sample:
            continue
        t = f["t"]
        if window and not 0 < t - window[-1][0] <= .21:
            window.clear()
        window = window[-6:] + [(t, sample)]
        for length in range(3, len(window) + 1):
            times, samples = zip(*window[-length:])
            for detector in (_posture, _wrists):
                for key, score, event in detector(times, samples):
                    items = candidates.setdefault(key, [])
                    if not items or event["start"] - items[-1][1]["end"] > .45:
                        items.append((score, event))
                    elif score > items[-1][0]:
                        items[-1] = score, event
    return sorted((e for items in candidates.values() for _, e in items),
                  key=lambda e: e["t"])

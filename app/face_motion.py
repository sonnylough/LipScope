"""Frame-local facial measurements and time-stamped movement candidates.

L/R denote the screen side. Positive yaw, pitch and roll point right, down
and clockwise. Angles are estimates from a generic face and uncalibrated
camera. Except for eyelid gaps (% of each eye's width), distances use the
visible outer-eye span as 100 units. No expression or intent is inferred.
"""
from functools import lru_cache
import math
import zipfile

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _reference():
    """Read the geometry packaged with the same local Face Landmarker."""
    try:
        from tracking import MODEL
        from mediapipe.tasks.cc.vision.face_geometry.proto import geometry_pipeline_metadata_pb2

        with zipfile.ZipFile(MODEL) as bundle:
            data = bundle.read("geometry_pipeline_metadata_landmarks.binarypb")
        proto = geometry_pipeline_metadata_pb2.GeometryPipelineMetadata.FromString(data)
        # Use upper-face rigid landmarks to keep jaw motion out of the pose fit.
        ids = np.array([4, 6, 10, 33, 54, 67, 117, 119, 121, 127, 129, 133,
                        143, 198, 263, 284, 297, 346, 348, 350, 356, 358, 362, 372, 420])
        xyz = np.asarray(proto.canonical_mesh.vertex_buffer).reshape(-1, 5)[:, :3]
        return ids, xyz[ids] * [1, -1, -1]
    except (OSError, ImportError, KeyError, ValueError, zipfile.BadZipFile):
        return None


def _pose(p, span):
    # A long virtual focal length centred on the face approximates weak
    # perspective. This avoids assuming the video is an uncropped camera view.
    reference = _reference()
    if reference is None:
        return {}
    ids, xyz = reference
    uv = p[ids].astype(np.float64)
    f = 10. * span
    camera = np.array([[f, 0., p[168, 0]], [0., f, p[168, 1]], [0., 0., 1.]])
    try:
        ok, rvec, tvec = cv2.solvePnP(xyz, uv, camera, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok or tvec[2, 0] <= 0:
            return {}
        predicted = cv2.projectPoints(xyz, rvec, tvec, camera, None)[0][:, 0]
        rot = cv2.Rodrigues(rvec)[0]
    except cv2.error:
        return {}
    error = np.sqrt(np.mean(np.sum((predicted - uv) ** 2, axis=1))) / span
    yaw = math.degrees(math.atan2(-rot[0, 2], rot[2, 2]))
    pitch = math.degrees(math.atan2(-rot[1, 2], math.hypot(rot[0, 2], rot[2, 2])))
    if error < .12 and abs(yaw) < 72 and abs(pitch) < 55:
        return {"yaw": round(yaw, 2), "pitch": round(pitch, 2)}
    return {}


def measure(p, width, height):
    """Measure a single frame. Call summarize() before exposing jaw deltas."""
    p = np.asarray(p)
    across = p[263] - p[33]
    span = math.hypot(*across)
    if not np.isfinite(span) or span < 12:
        return {}
    down = np.array([-across[1], across[0]]) / span
    eye = p[[33, 263]] * .5 + p[[133, 362]] * .5
    brow = p[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300]].reshape(2, 5, 2).mean(axis=1)
    mouth = (p[13] + p[14]) * .5
    marks = np.vstack((brow, eye, p[[1, 61, 291, 152]]))
    out = _pose(p, span)
    out["roll"] = round(math.degrees(math.atan2(across[1], across[0])), 2)
    out["points"] = (marks / [width, height]).round(5).tolist()

    def visible(points):
        return bool(np.all((points >= 0) & (points < [width, height])))

    # Gate per-feature measurements where clipping is evident. Landmark
    # predictions alone cannot reveal every real-world occlusion.
    if not visible(p[[33, 263]]) or abs(out.get("yaw", 90)) > 39:
        return out
    for i, (side, lids, ends, corner) in enumerate((
            ("L", [160, 159, 158, 144, 145, 153], [33, 133], 61),
            ("R", [385, 386, 387, 380, 374, 373], [362, 263], 291))):
        eye_axis = p[ends[1]] - p[ends[0]]
        eye_width = math.hypot(*eye_axis)
        if eye_width >= 6 and visible(p[lids]):
            normal = np.array([-eye_axis[1], eye_axis[0]]) / eye_width
            gaps = p[lids[3:]] - p[lids[:3]]
            out["eye" + side] = round(max(0., float(gaps.mean(axis=0) @ normal) * 100 / eye_width), 2)
        if visible(brow[i]):
            out["brow" + side] = round(float((eye[i] - brow[i]) @ down) * 100 / span, 2)
        if visible(p[corner]):
            out["corner" + side] = round(float((mouth - p[corner]) @ down) * 100 / span, 2)
    if visible(p[152]):
        out["_chin"] = round(float((p[152] - p[2]) @ down) * 100 / span, 2)
    return out


def _runs(frames, keys, split_jumps=False):
    """Split on gaps, implausible jumps, missing marks and very poor views."""
    group = []
    for f in frames:
        m = f.get("faceMotion") or {}
        usable = (f["found"] and f.get("quality", 1.) >= .18 and
                  all(m.get(k) is not None for k in keys))
        if group and usable and split_jumps:
            prev = group[-1]
            dt = f["t"] - prev["t"]
            jump = (not 0 < dt <= .065 or any(
                abs(m[k] - prev["faceMotion"][k]) > 15 for k in ("yaw", "pitch", "roll")))
            if prev.get("face") and f.get("face"):
                x, y, w, h = f["face"]
                X, Y, W, H = prev["face"]
                jump |= (abs(x + w / 2 - X - W / 2) > .35 * W or
                         abs(y + h / 2 - Y - H / 2) > .35 * H or
                         not .7 < w / max(W, .0001) < 1.4)
            if jump:
                yield group
                group = []
        if usable:
            group.append(f)
        elif group:
            yield group
            group = []
    if group:
        yield group


def _smooth(x):
    """Three-frame median to reject single-frame outliers, then low pass."""
    y = x.copy()
    y[1:-1] = np.median([x[:-2], x[1:-1], x[2:]], axis=0)
    # A reacquisition or an impending loss can displace a single edge frame.
    y[0], y[-1] = y[1], y[-2]
    padded = np.vstack((y[:1], y, y[-1:]))
    return (2 * y + padded[:-2] + padded[2:]) / 4


def _legs(y, threshold):
    """Find consecutive excursions with at least threshold prominence."""
    low = high = sign = 0
    legs = []
    for i, v in enumerate(y):
        if sign >= 0 and v > y[high]:
            high = i
        if sign <= 0 and v < y[low]:
            low = i
        if sign <= 0 and v - y[low] >= threshold:
            if sign < 0:
                legs.append((high, low))
            sign, high = 1, i
        elif sign >= 0 and y[high] - v >= threshold:
            if sign > 0:
                legs.append((low, high))
            sign, low = -1, i
    if sign:
        legs.append((low, high) if sign > 0 else (high, low))
    # Trim a long settled lead-in so event durations refer to actual motion.
    for a, b in legs:
        slack = abs(y[b] - y[a]) * .08
        a = max(i for i in range(a, b) if abs(y[i] - y[a]) <= slack)
        b = min(i for i in range(a + 1, b + 1) if abs(y[i] - y[b]) <= slack)
        yield a, b


def _event(kind, group, a, b, peak, title, detail):
    return dict(kind=kind, start=group[a]["t"], end=group[b]["t"],
                t=group[peak]["t"], title=title, detail=detail)


def _head_events(group, angle, threshold):
    y = [f["faceMotion"][angle] for f in group]
    ts = [f["t"] for f in group]
    legs = list(_legs(y, threshold))
    horizontal = angle == "yaw"
    i = 0
    while i < len(legs):
        a, b = legs[i]
        delta = y[b] - y[a]
        # Reserve “shake” for three alternating legs. A turn and return
        # alone is too ambiguous. A nod requires down then up.
        n = 3 if horizontal else 2
        sequence = legs[i:i+n]
        if (len(sequence) == n and (horizontal or delta > 0) and
                all(.075 <= ts[v] - ts[u] <= .72 for u, v in sequence) and
                all(ts[r[0]] - ts[l[1]] < .32 for l, r in zip(sequence, sequence[1:]))):
            end = sequence[-1][1]
            path = " → ".join(f"{y[k]:+.1f}°" for k in [a] + [v for u, v in sequence])
            yield _event("head", group, a, end, b,
                         "Shake-like motion" if horizontal else "Nod-like motion",
                         f"{angle.title()} {path} in {ts[end] - ts[a]:.2f} s.")
            i += n
        else:
            if .115 <= ts[b] - ts[a] <= 2.0:
                if horizontal:
                    title = "Turn toward screen " + ("right" if delta > 0 else "left")
                else:
                    title = "Head angles " + ("down" if delta > 0 else "up")
                yield _event("head", group, a, b, b, title,
                             f"{angle.title()} {y[a]:+.1f}° → {y[b]:+.1f}° "
                             f"over {ts[b] - ts[a]:.2f} s.")
            i += 1


def _blinks(group, eyes):
    # Both eyes must close and recover cleanly. Single-frame tracking
    # failures and a clip starting/ending with closed eyes do not count.
    baseline = np.percentile(eyes, 80, axis=0)
    if min(baseline) < 12:
        return
    relative = eyes / baseline
    opened = np.min(relative, axis=1) >= .73
    closed = np.max(relative, axis=1) <= .52
    a = None
    for b, is_open in enumerate(opened):
        if not is_open:
            continue
        if a is not None:
            dt = group[b]["t"] - group[a]["t"]
            if .1 <= dt <= .52 and np.count_nonzero(closed[a:b]) >= 2:
                peak = a + int(np.argmin(np.max(relative[a:b], axis=1)))
                if max(relative[peak]) <= .43:
                    yield _event("eyes", group, a, b, peak, "Blink candidate",
                                 f"Both lids narrowed and reopened in {dt:.2f} s. "
                                 f"L/R gaps {eyes[peak, 0]:.1f}% / "
                                 f"{eyes[peak, 1]:.1f}% of eye width.")
        a = b


def _feature_events(group, kind, values, threshold):
    y = values.mean(axis=1)
    m = [f["faceMotion"] for f in group]
    names = {"brows": ("Brows lifted", "Brows lowered"),
             "corners": ("Mouth corners rose", "Mouth corners lowered"),
             "jaw": ("Chin lowered", "Chin rose")}
    for a, b in _legs(y, threshold):
        dt = group[b]["t"] - group[a]["t"]
        delta = values[b] - values[a]
        positive = y[b] > y[a]
        if (not .115 <= dt <= 1.2 or
                min(delta if positive else -delta) < .48 * threshold or
                any(abs(m[b][k] - m[a][k]) > 8 for k in ("yaw", "pitch"))):
            continue
        name = names[kind][0 if positive else 1]
        if kind == "jaw":
            detail = f"Chin shifted {abs(delta[0]):.1f}% of eye span relative to the nose"
        else:
            detail = f"L/R moved {abs(delta[0]):.1f}% / {abs(delta[1]):.1f}% of eye span"
        yield _event(kind, group, a, b, b, name, f"{detail} in {dt:.2f} s.")


def summarize(frames):
    """Smooth continuous runs, add speeds and return seekable observations."""
    events = []
    angles = ["yaw", "pitch", "roll"]
    for group in _runs(frames, angles, split_jumps=True):
        if len(group) < 3:
            continue
        ts = np.array([f["t"] for f in group])
        poses = _smooth(np.array([[f["faceMotion"][k] for k in angles] for f in group], float))
        speed = np.linalg.norm(np.gradient(poses, ts, axis=0), axis=1)
        for f, pose, rate in zip(group, poses, speed):
            f["faceMotion"].update({k: round(float(v), 2) for k, v in zip(angles, pose)})
            f["faceMotion"]["headSpeed"] = round(float(rate), 1)
        events.extend(_head_events(group, "yaw", 10))
        events.extend(_head_events(group, "pitch", 8))
        events.extend(_features(group))
    for f in frames:
        if f.get("faceMotion"):
            f["faceMotion"].pop("_chin", None)
    return sorted(events, key=lambda e: e["t"])


def _features(run):
    for kind, keys, threshold in (("eyes", ["eyeL", "eyeR"], 0),
                                  ("brows", ["browL", "browR"], 2.4),
                                  ("corners", ["cornerL", "cornerR"], 3.2),
                                  ("jaw", ["_chin"], 5.5)):
        for group in _runs(run, keys):
            if len(group) < 3:
                continue
            vals = np.array([[f["faceMotion"][k] for k in keys] for f in group], float)
            # Keep brief lid closures intact. Smooth the slower channels.
            if kind == "eyes":
                yield from _blinks(group, vals)
                continue
            vals = _smooth(vals)
            if kind == "jaw":
                vals -= np.median(vals)
                ts = np.array([f["t"] for f in group])
                for f, v, rate in zip(group, vals[:, 0], np.gradient(vals[:, 0], ts)):
                    f["faceMotion"]["jaw"] = round(float(v), 2)
                    f["faceMotion"]["jawSpeed"] = round(abs(float(rate)), 1)
            else:
                for f, row in zip(group, vals):
                    f["faceMotion"].update({k: round(float(v), 2) for k, v in zip(keys, row)})
            # Fine landmarks can shift as detection switches to tracking.
            # Keep the measurements but omit the first 80 ms from events.
            yield from _feature_events(group[2:], kind, vals[2:], threshold)

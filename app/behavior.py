"""Summaries from visible landmarks only. Speech decoding never reads these scores."""
from collections import Counter
from statistics import median
import body_motion
import face_motion


def _runs(frames):
    run = []
    for f in frames:
        valid = f["found"] and f["quality"] >= .32 and f["mouth_px"] >= 12
        jump = False
        if run and valid:
            prev, now = run[-1].get("faceMotion") or {}, f.get("faceMotion") or {}
            jump = any(abs(now[k] - prev[k]) > 13 for k in ("yaw", "pitch", "roll")
                       if k in prev and k in now)
        if run and (not valid or f["t"] - run[-1]["t"] > .061 or
                    jump or not .80 < f["mouth_px"] / run[-1]["mouth_px"] < 1.25):
            yield run
            run = []
        if valid:
            run.append(f)
    if run:
        yield run


def _lip_events(frames):
    """Mark sustained excursions of the inner lip gap. Never join tracking gaps."""
    for run in _runs(frames):
        if len(run) < 6:
            continue
        raw = [100 * f["open"] for f in run]
        gap = [median(raw[max(0, i-1):i+2]) for i in range(len(run))]
        # Reversals must exceed 5 percentage points. Check actual nearby
        # extrema so clicking the event seeks to the measured video frame.
        lo = hi = 0
        falling = None
        turns = []
        for i, value in enumerate(gap):
            if value > gap[hi]:
                hi = i
            if value < gap[lo]:
                lo = i
            if falling is not True and gap[hi] - value >= 5:
                turns.append((hi, True))
                lo, falling = i, True
            elif falling is not False and value - gap[lo] >= 5:
                turns.append((lo, False))
                hi, falling = i, False
        if falling is not None:
            turns.append((lo if falling else hi, not falling))
        last = None
        for index, high in turns:
            a, b = max(0, index-1), min(len(raw), index+2)
            peak = (max if high else min)(range(a, b), key=raw.__getitem__)
            previous, last = last, peak
            if previous is None or peak - previous < 2:
                continue
            x, y = raw[previous], raw[peak]
            if (y - x if high else x - y) < 7:
                continue
            start, t = run[previous]["t"], run[peak]["t"]
            title = "Lips open wider" if high else ("Lips nearly meet" if y < 4 else "Lip gap narrows")
            detail = (f"The gap changed from {x:.1f}% to {y:.1f}% of mouth width "
                      f"in {t-start:.2f} s. Mouth width at the end was {run[peak]['mouth_px']:.0f} px.")
            yield dict(kind="lips", start=start, end=t, t=t, title=title, detail=detail)


def summarize(frames, comparison=None):
    events = list(_lip_events(frames))
    events.extend(face_motion.summarize(frames))
    events.extend(body_motion.summarize(frames))
    events.sort(key=lambda e: (e["t"], e["start"]))
    bodies = [f["bodyMotion"] for f in frames if f.get("bodyMotion")]
    counts = Counter(e["title"] for e in events)
    stats = dict(shoulders=sum(bool(b.get("shoulders")) for b in bodies), torso=sum(b.get("torsoTilt") is not None for b in bodies),
                 hands=sum(bool(b.get("hands")) for b in bodies),
                 eyes=sum("eyeL" in (f.get("faceMotion") or {}) and "eyeR" in (f.get("faceMotion") or {}) for f in frames),
                 head=sum("headSpeed" in (f.get("faceMotion") or {}) for f in frames),
                 blinks=counts["Blink candidate"], nods=counts["Nod-like motion"],
                 shakes=counts["Shake-like motion"])
    if comparison and comparison.get("used"):
        # Temporal overlap only. Keep movement thresholds independent of the words.
        linked = [e for e in events if comparison["start"] <= e["t"] < comparison["end"]]
        comparison["observations"] = dict(movements=len(linked),
                                          lipChanges=sum(e["kind"] == "lips" for e in linked))
    return dict(events=events, stats=stats,
                units=dict(time="Video seconds. t is the frame to inspect.",
                           open="Inner gap / mouth width, as a fraction",
                           pose="Approximate degrees in the image. Positive yaw right, pitch down, roll clockwise.",
                           headSpeed="Degrees per second", eye="Lid gap as % of eye width",
                           brow="Height above eye as % of outer eye span",
                           corner="Lift above lip midpoint as % of outer eye span",
                           jaw="Down from local median as % of outer eye span",
                           jawSpeed="% of outer eye span per second",
                           body="Sampled about every 0.16 s. Tilt in degrees. Wrist speedPx in pixels/s, speed in shoulder widths/s.",
                           points="Image fractions from top left. L and R are screen sides."),
                note="Movement estimates can reflect camera motion or occlusion. They do not verify words, intent or truthfulness.")

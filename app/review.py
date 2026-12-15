"""Independent sensitivity checks and optional per-word visual alignment."""
from statistics import median

import cv2
import numpy as np

from word_evidence import inspect_words


def _variants(images, fps):
    # Resample the same pixels. No generative enhancement or audio.
    for scale in (.96, 1.04):
        center = tuple((np.array(images.shape[1:][::-1]) - 1) / 2.)
        transform = cv2.getRotationMatrix2D(center, 0, scale)
        changed = np.stack([cv2.warpAffine(im, transform, im.shape[::-1],
                                           borderMode=cv2.BORDER_REPLICATE)
                            for im in images])
        yield f"Mouth scale {scale:.0%}", changed, 0
    trim = min(3, len(images) - 10)
    if trim > 0:
        yield f"Trim first {trim/fps:.2f} s", images[trim:], trim
        yield f"Trim last {trim/fps:.2f} s", images[:-trim], 0


def _same(a, b):
    return a.casefold().replace("'", "") == b.casefold().replace("'", "")


def _trial(name, choices, fs, scores, fps):
    return dict(label=name, start=fs[0]["t"], end=round(fs[-1]["t"] + 1/fps, 4),
                options=[c["text"] for c in choices],
                blankFrames=int((np.argmax(scores, axis=1) == 0).sum()), count=len(fs))


def _record_words(reference, aligned, label):
    """Compare each word to the same token across repeated forced alignments."""
    for base, other in zip(reference["words"], aligned["words"]):
        if base["word"] != other["word"]:
            continue
        samples = base.setdefault("samples", [])
        if not other["found"] or other["delta"] is None:
            continue
        same_token = base["token"] and base["token"] == other["token"]
        samples.append(dict(label=label, t=other["t"], delta=other["delta"],
                            rank=other["tokenRank"] if same_token else None))


def analyze_span(images, fs, scores, vocab, slices, fps, decode, rank, cancel,
                 repeat=False, expert=None):
    """Score original caption windows first, then check sensitivity on the same track.

    Repeated decoding uses the full continuous context and intersects each caption
    with the frames that remain. The expert text never enters the decoder.
    """
    reports = []
    for left, right, choices in slices:
        cancel()
        window = fs[left:right]
        valid = [f for f in window if f["found"]]
        if not valid or not choices:
            continue
        ref = scores[left:right]
        trial = _trial("Original input", choices, window, ref, fps)
        phrases = [("Expert", expert)] if expert else []
        phrases += [(f"AI {i+1}", c["text"]) for i, c in enumerate(choices[:3 if repeat else 1])]
        readings = []
        for source, phrase in phrases:
            cancel()
            row = inspect_words(ref, vocab, phrase, window)
            row.update(source=source, text=phrase)
            if repeat:
                _record_words(row, row, trial["label"])
            readings.append(row)
        reports.append(dict(start=trial["start"], end=trial["end"], checks=[trial],
                            readings=readings, leader=choices[0]["text"], tracked=len(valid),
                            medianWidth=round(median(f["mouth_px"] for f in valid), 1),
                            weakFrames=sum(f["quality"] < .42 for f in valid),
                            lexicalCount=len(vocab)-3, repeated=repeat,
                            bounds=(left, right)))

    if repeat and reports:
        for name, variant, offset in _variants(images, fps):
            cancel()
            _, test, _ = decode(variant)
            for report in reports:
                cancel()
                left, right = report["bounds"]
                a, b = max(offset, left), min(right, offset+len(test))
                if b-a < 5:
                    continue
                sample = test[a-offset:b-offset]
                report["checks"].append(_trial(name, rank(sample, vocab), fs[a:b], sample, fps))
                for reading in report["readings"]:
                    if not reading["words"]:
                        continue
                    cancel()
                    aligned = inspect_words(sample, vocab, reading["text"], fs[a:b])
                    _record_words(reading, aligned, name)

    for report in reports:
        report.pop("bounds")
        first = report["leader"]
        checks = report["checks"]
        stable = sum(bool(c["options"]) and _same(first, c["options"][0]) for c in checks)
        report["leadCount"] = stable
        for reading in report["readings"]:
            phrase = reading["text"]
            reading["shortlists"] = sum(any(_same(phrase, t) for t in c["options"]) for c in checks)
            for word in reading["words"]:
                samples = word.get("samples", [])
                ranks = [s["rank"] for s in samples if s["rank"] is not None]
                word["range"] = dict(best=min(ranks), worst=max(ranks), n=len(ranks)) if ranks else None
                word["kept"] = sum(s["delta"] > 0 for s in samples)
        report["summary"] = _summary(report)
    return reports


def _summary(report):
    checks, first, count = report["checks"], report["leader"], report["leadCount"]
    points = []
    if len(checks) > 1:
        points.append(f"“{first}” ranked first in {count} of {len(checks)} runs.")
        changed = next((r for r in checks[1:] if r["options"] and not _same(first, r["options"][0])), None)
        if changed:
            points.append(f"“{changed['label']}” changed the lead to “{changed['options'][0]}”.")
        elif count < len(checks):
            points.append("At least one run yielded no ranked alternative.")
        else:
            points.append("Agreement on the same clip cannot establish the wording.")
    else:
        points.append("Single pass. Analyze one short utterance of up to 14 seconds for repeat checks.")
    expert = report["readings"][0]
    if expert["source"] == "Expert":
        if expert["shortlists"] == 0:
            points.append("The full expert phrase never appeared in the independent shortlists.")
        if len(first.split()) + 2 < len(expert["text"].split()):
            points.append("The model produced a fragment. The full sentence remains unresolved.")
    return " ".join(points)


def finish(reports, frames, events):
    """Link each alignment anchor to a measurement and the surrounding motion."""
    by_time = {f["t"]: f for f in frames}
    for report in reports:
        for reading in report["readings"]:
            for row in reading["words"]:
                f = by_time[row["t"]]
                row["yaw"] = (f.get("faceMotion") or {}).get("yaw")
                row["width"] = f["mouth_px"] if row["found"] else None
                row["quality"] = f["quality"] if row["found"] else None
                row["movement"] = next((e["title"] for e in events if e["kind"] == "lips"
                                        and e["start"] <= row["t"] <= e["end"]), None)

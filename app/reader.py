"""Visual-only English transcription. No audio input or external services."""
import json
import os
import re
from concurrent.futures import CancelledError
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from tracking import LipTracker, activity_segments
from beam import candidates
from body_motion import BodyTracker
from behavior import summarize as summarize_behavior
import review as evidence_review

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
FPS = 25
REF = np.array([[102.073943, 94.272304], [156.361305, 93.578156],
                [129.003738, 135.903430], [129.313373, 157.822996]])
REF -= REF.mean(0)


@lru_cache(maxsize=1)
def model():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(6, max(2, (os.cpu_count() or 4) // 2))
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(MODELS / "lipread_ctc.int8.onnx"), opts,
                                providers=["CPUExecutionProvider"])
    vocab = json.loads((MODELS / "tokens.json").read_text(encoding="utf8"))
    return sess, vocab


def get_patch(frame, im):
    # Retain a bounded patch for temporal stabilization, not the whole image.
    h, w = im.shape[:2]
    pts = np.array(frame["anchors"][:3] + [frame["center"]]) * (w, h)
    c = pts[3]
    side = max(12, int(np.linalg.norm(pts[1] - pts[0]) * 1.53))
    xy = np.maximum((c - side).astype(int), 0)
    x, y = xy
    patch = cv2.cvtColor(im[y:int(c[1])+side, x:int(c[0])+side], cv2.COLOR_BGR2GRAY)
    return patch, pts, xy


def aligned(records):
    # Smooth relative landmarks while retaining frame-specific translation.
    n = len(records)
    valid = [i for i, rec in enumerate(records) if rec is not None]
    pts = np.array([records[i][1] for i in valid])
    if len(valid) != n:
        pts = np.stack([np.interp(np.arange(n), valid, x)
                        for x in pts.reshape(len(valid), -1).T], 1).reshape(n, 4, 2)
    deviations = pts - pts.mean(axis=1, keepdims=True)
    images = np.empty((n, 88, 88), dtype=np.uint8)
    for i, record in enumerate(records):
        if record is None:
            images[i] = images[i-1]
            continue
        patch, _, xy = record
        k = min(i, n-1-i, 6)
        s = deviations[i-k:i+k+1].mean(axis=0)
        # Least-squares orientation-preserving similarity transform.
        den = max(float(np.sum(s*s)), 1.)
        a = np.sum(s * REF) / den
        b = (s[:, 0] @ REF[:, 1] - s[:, 1] @ REF[:, 0]) / den
        rot = np.array([[a, -b], [b, a]])
        origin = s[-1] + pts[i].mean(0) - xy
        mat = np.column_stack((rot, 44. - rot @ origin))
        images[i] = cv2.warpAffine(patch, mat, (88, 88), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
    return images


def decode(images):
    sess, vocab = model()
    x = (images.astype(np.float32) / 255. - .421) / .165
    out = sess.run(["log_probs"], {"video": x[None, None]})[0].reshape(len(x), -1)
    ids = np.argmax(out, axis=-1)
    last = -1
    words = []
    for i, token in enumerate(ids):
        if token != last and 1 < token < len(vocab) - 1:
            piece = vocab[token]
            if piece.startswith("▁") or not words:
                words.append([i, "", False])
            words[-1][1] += piece.replace("▁", "")
            # Heuristic only; these scores are not calibrated word probabilities.
            words[-1][2] |= bool(out[i,token] < -.45)
        last = token
    return [(i, t, flag) for i, t, flag in words if t], out, vocab


def rank_readings(log_probs, vocab):
    choices = candidates(log_probs, vocab, limit=3)
    if not choices or choices[0]["margin"] < -2.5:
        return []
    scores = np.asarray([c["score"] for c in choices], dtype=np.float64)
    weights = np.exp(scores - scores.max())
    # Allocate integer tenths of a percent with largest-remainder rounding.
    exact = 1000 * weights / weights.sum()
    rounded = np.floor(exact).astype(int)
    rounded[np.argsort(rounded-exact)[:1000-int(rounded.sum())]] += 1
    readings = []
    for choice, part in zip(choices, rounded):
        phrase = re.sub(r"\bi\b", "I", choice["text"].lower())
        readings.append(dict(text=phrase[:1].upper()+phrase[1:], share=int(part)/10,
                             logScore=round(float(choice["score"]), 5)))
    return readings


def captions(words, frames, start, end, log_probs, vocab, slices=None):
    if not words:
        alternatives = rank_readings(log_probs, vocab)
        if not alternatives:
            return []
        if slices is not None:
            slices.append((0, len(frames), alternatives))
        return [dict(start=round(start,3), end=round(end,3), text=alternatives[0]["text"],
                     review=alternatives[0]["text"].lower().split(), alternatives=alternatives,
                     quality=round(float(np.mean([f["quality"] for f in frames])),3))]
    groups = [[]]
    for i, word, flag in words:
        group = groups[-1]
        if group and (i - group[-1][0] > 19 or
                      (i - group[0][0] > 74 and len(group) >= 6) or
                      sum(len(w) + 1 for _, w, _ in group) + len(word) > 57):
            groups.append([])
        groups[-1].append((i, word, flag))
    # Split the token stream on a blank immediately before the next word.
    # This keeps trailing subword pieces with their actual word.
    cuts = [0]
    for previous, following in zip(groups, groups[1:]):
        a, b = previous[-1][0]+1, following[0][0]
        blanks = [i for i in range(a,b) if int(log_probs[i].argmax()) == 0]
        cuts.append(blanks[-1]+1 if blanks else b)
    cuts.append(len(frames))
    lines = []
    for j, g in enumerate(groups):
        left = max(0, g[0][0] - 6)
        right = min(len(frames), g[-1][0] + 10)
        t0 = max(start, start + left/FPS)
        if lines:
            t0 = max(t0, lines[-1]["end"])
        t1 = min(end, start + right/FPS)
        if j+1 < len(groups):
            t1 = min(t1, start + (g[-1][0] + groups[j+1][0][0])/(2*FPS))
        alternatives = rank_readings(log_probs[cuts[j]:cuts[j+1]], vocab)
        if not alternatives:
            continue
        phrase = alternatives[0]["text"]
        if slices is not None:
            slices.append((cuts[j], cuts[j+1], alternatives))
        lines.append(dict(start=round(t0, 3), end=round(t1, 3), text=phrase,
                          alternatives=alternatives,
                          review=[w.lower() for _, w, flag in g if flag],
                          quality=round(float(np.mean([f["quality"] for f in frames[left:right]])), 3)))
    return lines


def analyze(path, start=0., end=None, target=None, progress=lambda *args: None,
            cancelled=lambda: False, expert_text=None):
    """Input is the app's silent constant-rate 25 fps video."""
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Could not decode this video.")
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        first = max(0, int(round(start * FPS)))
        last = min(count, int(round(end * FPS))) if end is not None else count
        if last - first < 10:
            raise ValueError("Choose at least 0.4 seconds of video.")
        if expert_text:
            if not isinstance(expert_text,str) or not re.search('[a-zA-Z]',expert_text) or len(expert_text)>180:
                raise ValueError("Enter an English reading of up to 180 characters.")
            if last-first > 14*FPS:
                raise ValueError("Choose a single utterance lasting up to 14 seconds.")
        if first:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        total = last - first
        frames, lines, records = [], [], []
        chunk_start = 0
        stats = dict(longest=0, decoded=0)
        spans, evidence = [], []
        last_valid = -1

        def check():
            if cancelled():
                raise CancelledError()

        def inspect(images, fs, logits, vocab, slices, expert=None):
            if not slices:
                return
            repeat = total <= 14 * FPS
            progress(.89 if expert else .87*len(frames)/total,
                     "Checking reading stability" if repeat else "Reviewing word alignment")
            evidence.extend(evidence_review.analyze_span(
                images, fs, logits, vocab, slices, FPS, decode, rank_readings, check,
                repeat=repeat, expert=expert))

        def flush(upto):
            nonlocal chunk_start, records
            check()
            usable = records[:upto-chunk_start]
            if usable:
                while usable and usable[-1] is None:
                    usable.pop()
            fs = frames[chunk_start:chunk_start+len(usable)]
            valid = [f for f in fs if f["found"]]
            stats["longest"] = max(stats["longest"],len(valid))
            # Permit subtle motion after tracking settles. Ignore initial jitter.
            if len(valid) >= 10:
                gaps = [f["open"] for f in valid]
                normal = sum(f["motion"] > .10 for f in valid) >= 6
                subtle = sum(f["motion"] > .045 for f in valid[6:]) >= 4
                if (normal or subtle) and max(gaps) - min(gaps) > .012:
                    progress(.83*upto/total, "Comparing English readings")
                    stats["decoded"] += 1
                    images = aligned(usable)
                    words, logits, vocab = decode(images)
                    if expert_text:
                        spans.append((len(valid),fs,logits,vocab,images))
                    else:
                        slices = []
                        lines.extend(captions(words, fs, fs[0]["t"], fs[-1]["t"]+1/FPS, logits, vocab, slices))
                        inspect(images, fs, logits, vocab, slices)
            records = records[upto-chunk_start:]
            chunk_start = upto

        progress(0, "Loading face tracker")
        with LipTracker(target=target, model_path=MODELS / "face_landmarker.task") as tracker, BodyTracker() as body:
            for i in range(total):
                check()
                ok, image = cap.read()
                if not ok:
                    break
                f = tracker.process(image, (first + i) / FPS)
                f["bodyMotion"] = body.measure(image, f)
                frames.append(f)
                if f["found"]:
                    if not records:
                        chunk_start = i
                    records.append(get_patch(f, image))
                    last_valid = i
                elif records:
                    records.append(None)
                    if i-last_valid >= 7:
                        flush(i+1)
                if len(records) >= 375:
                    # Place long-video boundaries at a local minimum in lip movement.
                    cut = min(range(i-99, i-6), key=lambda k:
                              sum(v["motion"] + .5*v["open"] for v in frames[k-4:k+5]))
                    flush(cut)
                    while records and records[0] is None:
                        records.pop(0)
                        chunk_start += 1
                if i % 5 == 0:
                    progress(.80*(i+1)/total, "Tracking lips, face and body")
        if records:
            flush(len(frames))
        check()
        if not frames:
            raise ValueError("No frames were decoded in this range.")
        start, end = first / FPS, (first+len(frames)) / FPS
        found = sum(f["found"] for f in frames)
        segments = activity_segments(frames, start, end)
        comparison = None
        if expert_text:
            if spans:
                # Choose a continuous tracked interval without using the supplied words.
                used, fs, logits, vocab, images = max(spans,key=lambda s:s[0])
                t0,t1 = fs[0]["t"],round(fs[-1]["t"]+1/FPS,3)
                quality=round(float(np.mean([f["quality"] for f in fs])),3)
                choices=rank_readings(logits,vocab)
                if choices:
                    lines.append(dict(start=t0,end=t1,text=choices[0]["text"],review=[],
                                      quality=quality,alternatives=choices))
                    from expert import compare
                    inspect(images, fs, logits, vocab, [(0, len(fs), choices)], expert_text)
                    progress(.98,"Scoring the supplied reading separately")
                    comparison=compare(logits,vocab,expert_text,choices)
                    comparison.update(start=t0,end=t1,used=used,total=len(frames),
                                      quality=quality,independent=choices)
                    notes=[]
                    if used<len(frames):
                        notes.append("The comparison only covers the longest usable stretch. Missing frames may contain words.")
                    if quality<.42:
                        notes.append("The mouth is hard to see.")
                    if len(choices[0]["text"].split())+2<len(expert_text.split()):
                        notes.append("The AI recovered a much shorter fragment. A full sentence may score poorly even when some words match.")
                    if len(choices[0]["text"].split())<=2:
                        notes.append("The AI reading is a short fragment. Another reading may fit.")
                    comparison["caution"]=" ".join(notes)
            if comparison is None:
                comparison=dict(expert=expert_text,choices=[],independent=[],share=None,rank=None,
                                ai=None,used=0,total=len(frames),start=start,end=end,
                                status="insufficient",conclusion="No comparable word sequence was recovered. The expert reading remains unverified.")
        check()
        progress(.99, "Measuring movement over time")
        behavior = summarize_behavior(frames, comparison)
        evidence_review.finish(evidence, frames, behavior["events"])
        for f in frames:
            for k in ("anchors", "span", "center"):
                f.pop(k, None)
            for key in ("lips", "inner"):
                f[key] = [[round(x, 4), round(y, 4)] for x, y in f[key]]
        reason = None
        if not lines:
            reason = ("no_face" if not found else "short_track" if stats["longest"] < 10
                      else "low_motion" if not stats["decoded"] else "no_words")
        return dict(start=start, end=end, fps=FPS, frames=frames, captions=lines,
                    reason=reason, diagnostics=stats, comparison=comparison, target=target,
                    shareMeaning="Relative CTC weights among displayed alternatives only. Not calibrated accuracy.",
                    segments=segments, tracked=found, count=len(frames), behavior=behavior, evidence=evidence)
    finally:
        cap.release()

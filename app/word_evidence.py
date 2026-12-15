"""Review a proposed phrase against one visual CTC sequence, offline."""
import math

import numpy as np

from beam import _forward
from expert import _segmentations, _words


NOTE = ("Times mark emissions forced to fit the proposed words. They do not locate "
        "speech boundaries. Positive deltas favor retaining a word, negative deltas "
        "favor omission. These are natural log score differences, sensitive to "
        "phrase length and tokenization. They cannot verify what was said.")


def _viterbi(scores, seq):
    """Return the emitted token index at each frame or -1 for a blank."""
    labels = np.zeros(2 * len(seq) + 1, dtype=np.intp)
    labels[1::2] = seq
    # Skip the blank only between consecutive different tokens.
    skip = (labels[2:] != 0) & (labels[2:] != labels[:-2])
    prev = np.full(len(labels), -np.inf)
    prev[0] = 0.
    trace = np.zeros((len(scores), len(labels)), dtype=np.int8)
    for i, row in enumerate(scores):
        cur = prev.copy()
        advance = prev[:-1] > cur[1:]
        trace[i, 1:] = advance
        np.maximum(cur[1:], prev[:-1], out=cur[1:])
        jump = skip & (prev[:-2] > cur[2:])
        trace[i, 2:][jump] = 2
        np.maximum(cur[2:], prev[:-2], out=cur[2:], where=skip)
        prev = cur + row[labels]
    state = len(labels) - (1 if prev[-1] >= prev[-2] else 2)
    if not np.isfinite(prev[state]):
        return None
    path = np.empty(len(scores), dtype=np.intp)
    for i in range(len(scores) - 1, -1, -1):
        path[i] = state // 2 if state % 2 else -1
        state -= int(trace[i, state])
    return path


def _groups(seq, vocab, words):
    """Map SentencePiece tokens to exact words, including apostrophes."""
    groups = []
    pieces = [vocab[k] for k in seq]
    for i, piece in enumerate(pieces):
        if "▁" in piece[1:]:
            return None
        if i == 0 or piece.startswith("▁"):
            groups.append([])
        groups[-1].append(i)
    text = ["".join(pieces[i] for i in g).lstrip("▁") for g in groups]
    return groups if text == words else None


def _number(x, digits=5):
    if x is None or not math.isfinite(float(x)):
        return None
    return round(float(x), digits)


def _at_peak(row, vocab, seq, group):
    """Compare a single raw piece to nonblank lexical pieces at this frame."""
    result = dict(token=None, tokenRank=None, peakLeader=None, peakIsBlank=None)
    if len(group) != 1:
        return result
    token = seq[group[0]]
    raw = row[2:-1]
    high = float(raw.max())
    winners = np.flatnonzero(raw == high)
    result["token"] = vocab[token]
    result["tokenRank"] = 1 + int(np.count_nonzero(raw > row[token]))
    if len(winners) == 1:
        result["peakLeader"] = vocab[int(winners[0]) + 2]
    # Unknown and EOS labels cannot contribute evidence for English words.
    if row[0] != high:
        result["peakIsBlank"] = bool(row[0] > high)
    return result


def inspect_words(log_probs, vocab, phrase, frames):
    """Compare each word to omission, holding all other token choices fixed.

    Pass exactly the frame dicts used for these logits, including any gaps.
    first/last refer to the first/last emission time in seconds, not duration.
    firstToken/lastToken are zero-based positions in the retained sequence.
    """
    out = dict(status="unavailable", reason=None, words=[], logScore=None,
               blankLogScore=None, deltaBlank=None, note=NOTE)

    def fail(reason):
        return dict(out, reason=reason)

    words = _words(phrase) if isinstance(phrase, str) else []
    if not words or not any(ch.isalpha() for word in words for ch in word):
        return fail("Enter an English phrase to inspect.")
    scores = np.asarray(log_probs, dtype=np.float64)
    if (scores.ndim != 2 or not len(scores) or vocab is None or
            scores.shape[1] != len(vocab) or len(vocab) < 4 or
            np.isnan(scores).any() or np.isposinf(scores).any()):
        return fail("No usable model scores for this selection.")
    if (frames is None or len(frames) != len(scores) or
            any(_number(f.get("t")) is None for f in frames) or
            any(b["t"] <= a["t"] for a, b in zip(frames, frames[1:]))):
        return fail("The frame timestamps do not match the model output.")
    if not any(f.get("found") for f in frames):
        return fail("The speaker was not tracked in this interval.")
    blank = float(scores[:, 0].sum())
    out["blankLogScore"] = _number(blank)
    failed = "The proposed words could not be aligned to these frames."
    seqs = _segmentations(scores, vocab, "▁" + "▁".join(words))
    if not seqs:
        return fail(failed)
    masses = _forward(scores, seqs)
    index = int(np.argmax(masses))
    seq, full = seqs[index], float(masses[index])
    if not math.isfinite(full):
        return fail(failed)
    groups = _groups(seq, vocab, words)
    path = _viterbi(scores, seq)
    if groups is None or path is None:
        return fail(failed)
    shortened = [seq[:g[0]] + seq[g[-1]+1:] for g in groups]
    # _forward needs a nonempty target. With a single word, the exact
    # alternative is the one all-blank path.
    without = _forward(scores, shortened) if len(words) > 1 else [blank]
    rows = []
    for word, group, omitted in zip(words, groups, without):
        positions = np.flatnonzero((path >= group[0]) & (path <= group[-1]))
        lexical = [i for i in positions if any(c.isalnum() for c in vocab[seq[path[i]]])]
        if not lexical:
            return fail(failed)
        peak = max(lexical, key=lambda i: scores[i, seq[path[i]]])
        f = frames[peak]
        found = bool(f.get("found"))
        gap = f.get("open") if found else None
        yaw = (f.get("faceMotion") or {}).get("yaw") if found else None
        delta = _number(full - omitted)
        if delta is None:
            verdict, detail = "unavailable", "The shorter sequence has no finite score."
        elif delta == 0:
            verdict, detail = "tie", "Both versions scored equally at the displayed precision."
        elif delta > 0:
            verdict, detail = "keep", "The model scored the phrase higher with this word."
        else:
            verdict, detail = "omit", "The model scored the phrase higher without this word."
        if not found:
            detail += " Tracking was missing at the forced peak."
        rows.append(dict(word=word.lower(), t=float(f["t"]),
                         first=float(frames[positions[0]]["t"]),
                         last=float(frames[positions[-1]]["t"]),
                         firstToken=group[0], lastToken=group[-1], found=found,
                         gapPct=_number(100 * gap, 1) if gap is not None else None,
                         yaw=_number(yaw, 1), delta=delta, verdict=verdict, detail=detail,
                         **_at_peak(scores[peak], vocab, seq, group)))
    return dict(out, status="ok", logScore=_number(full), deltaBlank=_number(full-blank),
                words=rows)

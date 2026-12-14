"""Compare one supplied English reading with the independent CTC shortlist."""
import math
import re
import unicodedata

import numpy as np

from beam import _forward


MEANING = ("Relative model weight among the distinct readings shown, based on "
           "the same video frames. This does not measure transcription accuracy.")
WIDTH = 16


def _words(text):
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'")
    if any(ch.isalpha() and not ch.isascii() for ch in text):
        return []
    return re.findall(r"[A-Z0-9]+(?:'[A-Z0-9]+)*", text.upper())


def _key(words):
    return " ".join(words).replace("'", "")


def _segmentations(scores, vocab, target):
    """Constrain the token search to spell the submitted text exactly.

    At each character boundary keep a bounded set of competing tokenizations.
    The prefix tracks CTC mass for every possible ending time, separately for
    paths ending in a blank and in a repeated label. A backward best-path
    estimate helps us keep prefixes likely to finish within the available time.
    The final scorer uses the original log probabilities without pruning time.
    """
    pieces = {vocab[i]: i for i in range(2, len(vocab)-1) if vocab[i]}
    n, frames = len(target), len(scores)
    max_piece = max(map(len, pieces), default=0)
    if not max_piece or n-1 > frames * max_piece:
        return []
    incoming = [[] for _ in range(n+1)]
    # Only the search estimate needs finite cumulative differences.
    cumulative = {}

    def sums(token):
        if token not in cumulative:
            cumulative[token] = np.r_[0., np.cumsum(np.maximum(scores[:, token], -1.e6))]
        return cumulative[token]

    blank = sums(0)
    future = np.full((n+1, frames+1), -np.inf)
    future[n] = blank[-1] - blank
    for pos in range(n-1, -1, -1):
        best = np.full(frames, -np.inf)
        for end in range(pos+1, min(n, pos+max_piece)+1):
            token = pieces.get(target[pos:end])
            if token is None or not np.isfinite(future[end]).any():
                continue
            incoming[end].append((pos, token))
            u = sums(token)
            # Emit this piece at least once. Repeating it consumes more
            # frames. Here the suffix is optimistic at repeated boundaries.
            tail = u[1:] + future[end, 1:]
            paths = np.maximum.accumulate(tail[::-1])[::-1] - u[:-1]
            np.maximum(best, paths, out=best)
        future[pos, :-1] = (np.maximum.accumulate((best+blank[:-1])[::-1])[::-1]
                            - blank[:-1])

    beams = {}
    for pos in range(n+1):
        options = []
        # A sliced phrase may begin with a standalone piece rather than ▁.
        if pos in (0, 1) and np.isfinite(future[pos, 0]):
            options.append((future[pos, 0], (), blank, np.full(frames+1, -np.inf)))
        for previous, token in incoming[pos]:
            prefix = beams.get(previous)
            if not prefix:
                continue
            seqs, pb, pn = prefix
            # The same label can start a new piece only after a blank.
            prior = np.logaddexp(pb[:, :-1], pn[:, :-1])
            repeated = [j for j, seq in enumerate(seqs) if seq and seq[-1] == token]
            if repeated:
                prior[repeated] = pb[repeated, :-1]
            u = sums(token)
            # Sum over all possible times at which the next label starts,
            # followed by its repeats and zero or more trailing blanks.
            nb = np.full_like(pb, -np.inf)
            nb[:, 1:] = u[1:] + np.logaddexp.accumulate(prior-u[:-1], axis=1)
            b = np.full_like(pb, -np.inf)
            b[:, 1:] = blank[1:] + np.logaddexp.accumulate(nb[:, :-1]-blank[:-1], axis=1)
            mass = np.logaddexp(b, nb)
            merit = mass[:, -1] if pos == n else np.max(mass + future[pos], axis=1)
            for j, seq in enumerate(seqs):
                if math.isfinite(merit[j]):
                    options.append((merit[j], seq + (token,), b[j], nb[j]))
        if options:
            options.sort(key=lambda item: item[0], reverse=True)
            kept = options[:WIDTH]
            if pos == n:
                return [k[1] for k in kept if k[1]]
            beams[pos] = ([k[1] for k in kept], np.stack([k[2] for k in kept]),
                          np.stack([k[3] for k in kept]))
        beams.pop(pos-max_piece, None)
    return []


def _score(scores, vocab, words):
    target = '▁' + '▁'.join(words)
    seqs = _segmentations(scores, vocab, target)
    if not seqs:
        return None
    # Same exact sum over all CTC alignments as the independent AI readings.
    best = float(np.max(_forward(scores, seqs)))
    return best if math.isfinite(best) else None


def _shares(rows):
    if len(rows) == 1:
        rows[0].update(share=None, shareLabel="—")
        return
    weights = np.exp(np.array([r["logScore"] - rows[0]["logScore"] for r in rows]))
    exact = 1000. * weights / weights.sum()
    tenths = np.floor(exact).astype(int)
    tenths[np.argsort(tenths-exact, kind="stable")[:1000-int(tenths.sum())]] += 1
    for row, raw, part in zip(rows, exact, tenths):
        pct = float(raw) / 10.
        label = "<0.1%" if pct < .1 else ">99.9%" if pct > 99.9 else f"{part/10:.1f}%"
        # Underflow or machine rounding can hide a nonzero competitor.
        # Keep the inequality for display and avoid reporting false certainty.
        visible = int(part)/10 if .1 <= pct <= 99.9 else pct
        row.update(share=visible if 0. < visible < 100. else None, shareLabel=label)


def compare(log_probs, vocab, expert, ai_options):
    """Return JSON-ready ranks for one short selection and independent options.

    AI options must come from rank_readings on these identical frames. A
    supplied match reuses its independent score and is counted only once.
    """
    expert = " ".join(expert.split()) if isinstance(expert, str) else ""
    out = dict(expert=expert, ai="", rank=None, share=None, shareLabel="—",
               choices=[], status="unscorable", shareMeaning=MEANING)

    def fail(reason, message):
        return dict(out, reason=reason, conclusion=message)

    words = _words(expert)
    if not words or not any(c.isalpha() for w in words for c in w):
        return fail("invalid_text", "Enter a short English reading for the selected clip.")
    if log_probs is None or vocab is None or not ai_options:
        return fail("no_evidence", "No independent visual reading is available for comparison.")
    scores = np.asarray(log_probs, dtype=np.float64)
    if (scores.ndim != 2 or scores.shape[1] != len(vocab) or
            not len(scores) or len(vocab) < 4 or np.isnan(scores).any() or
            np.isposinf(scores).any() or not np.isfinite(scores[:, 2:-1]).any() or
            np.logaddexp.reduce(scores[:, 2:-1].max(axis=1)) < math.log(.005)):
        return fail("no_evidence", "The clip has no usable visual speech evidence.")

    key = _key(words)
    distinct = {}
    for option in ai_options[:3]:
        text = str(option.get("text", "")).strip()
        normalized = _key(_words(text))
        score = option.get("logScore")
        if not normalized or score is None or not math.isfinite(float(score)):
            continue
        if normalized not in distinct or score > distinct[normalized]["logScore"]:
            distinct[normalized] = dict(text=text, logScore=float(score),
                                        isExpert=normalized == key, isAI=True)
    if not distinct:
        return fail("no_evidence", "No usable independent reading was found.")
    top = max(distinct.values(), key=lambda row: row["logScore"])
    blank = float(scores[:, 0].sum())
    if top["logScore"] - blank < -2.5:
        return fail("no_evidence", "The blank reading dominates. No comparison is available.")
    out["ai"] = top["text"]
    if key not in distinct:
        score = _score(scores, vocab, words)
        if score is None:
            return fail("no_alignment", "This reading cannot be aligned to the selected frames.")
        distinct[key] = dict(text=expert, logScore=round(score, 5), isExpert=True, isAI=False)

    rows = sorted(distinct.values(), key=lambda row: -row["logScore"])
    _shares(rows)
    selected = distinct[key]
    rank = 1 + sum(r["logScore"] > selected["logScore"] for r in rows)
    if len(rows) == 1:
        conclusion = "Both readings agree. There is no second distinct reading to compare."
    elif selected is top:
        conclusion = "The supplied reading matches the leading independent reading."
    elif rank == 1 and selected["logScore"] == top["logScore"]:
        conclusion = "The supplied reading ties the leading independent reading."
    elif rank == 1:
        conclusion = "The supplied reading ranks first among the compared options."
    else:
        conclusion = f"The supplied reading ranks {rank} of {len(rows)} among the compared options."
    out.update(status="ok", reason=None, rank=rank, choices=rows, conclusion=conclusion,
               share=selected["share"], shareLabel=selected["shareLabel"],
               logScore=selected["logScore"], matched=selected["isAI"])
    return out

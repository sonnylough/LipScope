"""English SentencePiece CTC decoding, using only the supplied visual logits.

Search is pruned. Every retained token sequence is then scored by the full
CTC forward recurrence, including alignments dropped during the search.
"""
from heapq import nlargest
from math import exp, isfinite, log
import re

import numpy as np


def _propose(scores, width):
    # Prefix -> mass ending in (blank, non-blank). Renormalize each frame
    # by a shared factor. Search uses relative masses, never as final scores.
    beam = {(): (1., 0.)}
    for row in scores:
        peak = float(row.max())
        if not isfinite(peak):
            return []
        labels = np.flatnonzero(row[2:-1] >= peak - 13.) + 2
        if len(labels) > 16:
            labels = labels[np.argpartition(row[labels], -16)[-16:]]
        options = [(int(i), exp(float(row[i]) - peak)) for i in labels]
        blank = exp(float(row[0]) - peak)
        new = {}
        for prefix, (b, nb) in beam.items():
            total = b + nb
            tail = prefix[-1] if prefix else None
            cell = new.setdefault(prefix, [0., 0.])
            cell[0] = total * blank
            if tail is not None and nb:
                # A repeated token with no intervening blank stays here.
                cell[1] += nb * exp(float(row[tail]) - peak)
            for label, p in options:
                # To emit the same label twice requires an intervening blank.
                mass = b if label == tail else total
                if mass:
                    new.setdefault(prefix + (label,), [0., 0.])[1] += mass * p
        kept = nlargest(width, new, key=lambda key: sum(new[key]))
        norm = sum(new[kept[0]])
        if not norm:
            return []
        beam = {k: (new[k][0] / norm, new[k][1] / norm)
                for k in kept if sum(new[k]) > norm * 1.e-11}
    return [k for k in beam if k]


def _forward(scores, sequences):
    """Batched exact log P(sequence | video) over all CTC alignments."""
    n = len(sequences)
    lengths = np.array([len(seq) * 2 for seq in sequences])
    labels = np.zeros((n, int(lengths.max()) + 1), dtype=np.intp)
    for j, seq in enumerate(sequences):
        labels[j, 1:lengths[j]:2] = seq
    # States alternate blank and token. Skip the blank only between
    # consecutive *different* tokens.
    skip = (labels[:, 2:] != 0) & (labels[:, 2:] != labels[:, :-2])
    prev = np.full(labels.shape, -np.inf)
    prev[:, 0] = 0.
    for row in scores:
        cur = prev.copy()
        np.logaddexp(prev[:, 1:], prev[:, :-1], out=cur[:, 1:])
        np.logaddexp(cur[:, 2:], prev[:, :-2], out=cur[:, 2:], where=skip)
        cur += row[labels]
        prev = cur
    indices = np.arange(n)
    return np.logaddexp(prev[indices, lengths], prev[indices, lengths - 1])


def _render(seq, vocab):
    raw = ''.join(vocab[i] for i in seq).replace('▁', ' ')
    words = raw.lower().split()
    if not words or not any(c.isalpha() for c in raw):
        return ''
    # At a slice boundary a trailing suffix from the previous word can
    # survive on its own. Keep standalone A/I and explicit word starts.
    if (not raw.startswith(' ') and len(words[0]) == 1 and
            words[0] not in ('a', 'i') and any('▁' in vocab[i] for i in seq)):
        return ''
    if any(w.startswith("'") or w.endswith("'") or "''" in w for w in words):
        return ''
    text = ' '.join(words)
    text = re.sub(r"\bi\b", 'I', text)
    return text[:1].upper() + text[1:]


def candidates(log_probs, vocab, limit=3):
    """Rank distinct readings for a [time, vocabulary] natural-log matrix.

    Each score is the log CTC mass of the best retained tokenization of
    that reading. The margin is its log ratio to the all-blank path.
    Ignore readings below 0.5% of blank mass or 0.001% of the top reading.
    These are suppression heuristics, not calibrated confidence estimates.
    Indices 0, 1 and the final index are blank, unknown and EOS respectively.
    """
    limit = int(limit)
    if limit < 1:
        return []
    scores = np.asarray(log_probs)
    if scores.size == 0:
        return []
    if scores.ndim != 2 or scores.shape[1] != len(vocab) or len(vocab) < 4:
        raise ValueError("Expected one log probability per frame and vocabulary token.")
    scores = scores.astype(np.float64, copy=True)
    scores[:, [1, -1]] = -np.inf
    if np.isnan(scores).any() or np.isposinf(scores).any():
        return []
    seqs = _propose(scores, max(24, 6 * limit))
    if not seqs:
        return []
    logp = _forward(scores, seqs)
    # Keep the margin JSON-safe for deterministic test inputs with zero
    # blank probability. The model normally produces finite log scores.
    blank = float(np.where(np.isneginf(scores[:, 0]), -745., scores[:, 0]).sum())
    ranked, seen = [], set()
    threshold = blank + log(.005)
    for idx in np.argsort(-logp, kind='stable'):
        score = float(logp[idx])
        if not isfinite(score) or score < threshold:
            break
        text = _render(seqs[idx], vocab)
        # Spelling variants differing only by apostrophes sound identical.
        key = text.lower().replace("'", "")
        if not key or key in seen:
            continue
        seen.add(key)
        ranked.append(dict(text=text, score=score, margin=score - blank))
        if len(ranked) >= limit:
            break
        threshold = max(threshold, score + log(.00001))
    return ranked

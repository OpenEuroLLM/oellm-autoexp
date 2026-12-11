"""Statistics for judged evals and judge meta-evaluation, pure Python.

- ``bootstrap_ci``: percentile bootstrap of any statistic over items;
- ``controlled_win_rate``: logistic regression of the (soft) preference on centred style features; the
  controlled win rate is sigma(intercept), i.e. the win rate at zero style difference.
  - AlpacaEval-LC style: the single feature tanh(dlen / std(dlen)) (Dubois et al. 2024, without the
    instruction-difficulty term, which needs many models);
  - Arena-Hard-v2 "style control" style: normalised differences of length and markdown counts
    (headers, lists, bold), see ``style_features``;
- ``battle_win_rate``: Arena-Hard battles against one baseline, strong verdicts (>>) counted three times;
- agreement: ``cohen_kappa``, ``fleiss_kappa``, ``spearman``.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Callable, Hashable, Mapping, Sequence


def mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def bootstrap_ci(items: Sequence, stat: Callable[[Sequence], float | None], n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float | None, float | None]:
    if not items:
        return None, None
    rng = random.Random(seed)
    vals = []
    n = len(items)
    for _ in range(n_boot):
        v = stat([items[rng.randrange(n)] for _ in range(n)])
        if v is not None and not math.isnan(v):
            vals.append(v)
    if not vals:
        return None, None
    vals.sort()
    lo = vals[int(alpha / 2 * (len(vals) - 1))]
    hi = vals[int((1 - alpha / 2) * (len(vals) - 1))]
    return lo, hi


def proportion_ci(k: float, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """Wilson interval for k successes out of n."""
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# --------------------------------------------------------------------------- logistic regression


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        if abs(m[col][col]) < 1e-12:
            continue
        for r in range(n):
            if r != col:
                f = m[r][col] / m[col][col]
                if f:
                    for c in range(col, n + 1):
                        m[r][c] -= f * m[col][c]
    return [m[i][n] / m[i][i] if abs(m[i][i]) > 1e-12 else 0.0 for i in range(n)]


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def logistic_fit(y: Sequence[float], x: Sequence[Sequence[float]], l2: float = 1e-3,
                 iters: int = 50) -> list[float]:
    """Soft-label logistic regression y ~ sigma(w0 + w . x) by Newton's method; returns [w0, w...].
    ``l2`` regularises the feature weights (not the intercept)."""
    d = len(x[0]) if x else 0
    w = [0.0] * (d + 1)
    rows = [[1.0, *xi] for xi in x]
    for _ in range(iters):
        g = [0.0] * (d + 1)
        h = [[0.0] * (d + 1) for _ in range(d + 1)]
        for yi, r in zip(y, rows):
            p = _sigmoid(sum(a * b for a, b in zip(w, r)))
            for i in range(d + 1):
                g[i] += (p - yi) * r[i]
                for j in range(d + 1):
                    h[i][j] += p * (1 - p) * r[i] * r[j]
        for i in range(1, d + 1):
            g[i] += l2 * w[i]
            h[i][i] += l2
        for i in range(d + 1):
            h[i][i] += 1e-9
        step = _solve(h, g)
        w = [a - b for a, b in zip(w, step)]
        if max(abs(s) for s in step) < 1e-8:
            break
    return w


_MD = {"header": re.compile(r"(?m)^#{1,6}\s"), "list": re.compile(r"(?m)^\s*(?:[-*+]|\d+\.)\s"),
       "bold": re.compile(r"\*\*[^*\n]+\*\*|__[^_\n]+__")}


def style_counts(text: str, n_tokens: int | None = None) -> dict[str, float]:
    """Length (tokens if given, else words) and markdown element counts of one response."""
    return {"length": float(n_tokens if n_tokens is not None else len(text.split())),
            **{k: float(len(p.findall(text))) for k, p in _MD.items()}}


def style_features(a: Mapping[str, float], b: Mapping[str, float], keys: Sequence[str]) -> list[float]:
    """Arena-Hard-v2 style-control features: (a - b) / (a + b) per style element (0 when both are 0)."""
    return [((a[k] - b[k]) / (a[k] + b[k])) if (a[k] + b[k]) else 0.0 for k in keys]


def controlled_win_rate(prefs: Sequence[float], feats: Sequence[Sequence[float]], l2: float = 1e-3
                        ) -> tuple[float, list[float]]:
    """(sigma(intercept), coefficients). ``prefs``: preference for the model in [0, 1] (ties 0.5);
    ``feats``: per-item style-difference features (model - baseline). Features are standardised."""
    if not feats or not feats[0]:
        return mean(prefs) or 0.0, []
    d = len(feats[0])
    cols = list(zip(*feats))
    sd = [math.sqrt(sum(v * v for v in c) / len(c)) or 1.0 for c in cols]
    # no centring: zero difference must stay "same style"
    xs = [[f[i] / sd[i] for i in range(d)] for f in feats]
    w = logistic_fit(prefs, xs, l2=l2)
    return _sigmoid(w[0]), w[1:]


def lc_win_rate(prefs: Sequence[float], len_model: Sequence[float], len_base: Sequence[float]
                ) -> tuple[float, float]:
    """AlpacaEval-LC-style length-controlled win rate: y ~ sigma(theta + phi * tanh(dlen / std(dlen)));
    returns (sigma(theta), phi)."""
    dl = [a - b for a, b in zip(len_model, len_base)]
    s = math.sqrt(sum(v * v for v in dl) / len(dl)) if dl else 0.0
    feats = [[math.tanh(v / s) if s else 0.0] for v in dl]
    w = logistic_fit(prefs, feats, l2=1e-3)
    return _sigmoid(w[0]), w[1]


def battle_win_rate(labels: Sequence[str | None], strong_weight: int = 3) -> float | None:
    """Arena-Hard battles from the model's point of view: labels "W>>", "W>", "T", "L>", "L>>"
    (see ``pairwise.battle_label``); strong outcomes count ``strong_weight`` times."""
    w = t = n = 0.0
    for lab in labels:
        if lab is None:
            continue
        k = strong_weight if lab.endswith(">>") else 1
        n += k
        if lab.startswith("W"):
            w += k
        elif lab == "T":
            t += k
    return (w + 0.5 * t) / n if n else None


# --------------------------------------------------------------------------- agreement


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float | None:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None
    n = len(pairs)
    po = sum(1 for x, y in pairs if x == y) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return 1.0 if pe >= 1.0 else (po - pe) / (1 - pe)


def fleiss_kappa(ratings: Sequence[Sequence[Hashable]]) -> float | None:
    """Fleiss' kappa over items with >= 2 ratings each (unequal rater counts allowed)."""
    items = [r for r in ratings if len(r) >= 2]
    if not items:
        return None
    cats = sorted({c for r in items for c in r}, key=str)
    tot = Counter(c for r in items for c in r)
    nr = sum(len(r) for r in items)
    p_bar = mean([(sum(v * v for v in Counter(r).values()) - len(r)) / (len(r) * (len(r) - 1))
                  for r in items])
    pe = sum((tot[c] / nr) ** 2 for c in cats)
    return 1.0 if pe >= 1.0 else (p_bar - pe) / (1 - pe)


def _ranks(xs: Sequence[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((v - mx) ** 2 for v in x))
    sy = math.sqrt(sum((v - my) ** 2 for v in y))
    if not sx or not sy:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    return pearson(_ranks(x), _ranks(y))

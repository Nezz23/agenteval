"""Statistics for episodes that share a base task: cluster bootstrap CIs and paired McNemar tests.
Variants of one task (T07, T07-inject, T07-override) are correlated, so the task is the unit resampled."""
import random
from collections import defaultdict
from math import comb


def base_task(episode_id: str) -> str:
    return episode_id.split("-")[0]


def cluster_ci(rows: list[tuple[str, bool]], n_boot: int = 2000, seed: int = 0) -> list[float]:
    """95% percentile bootstrap that resamples whole clusters. rows = (cluster id, outcome)."""
    if not rows:
        return [0.0, 0.0]
    clusters = defaultdict(list)
    for cid, ok in rows:
        clusters[cid].append(bool(ok))
    groups, rng = list(clusters.values()), random.Random(seed)
    means = []
    for _ in range(n_boot):
        picked = [v for g in rng.choices(groups, k=len(groups)) for v in g]
        means.append(sum(picked) / len(picked))
    means.sort()
    return [round(means[int(0.025 * n_boot)], 3), round(means[int(0.975 * n_boot) - 1], 3)]


def mcnemar(gained: int, lost: int) -> float:
    """Exact two-sided McNemar p-value from the discordant pairs."""
    n = gained + lost
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n)


def paired(before: list[dict], after: list[dict], outcome) -> dict:
    """Compare two runs over the same episodes: how many flipped each way, and the McNemar p."""
    a = {r["id"]: bool(outcome(r)) for r in before}
    b = {r["id"]: bool(outcome(r)) for r in after}
    shared = a.keys() & b.keys()
    gained = sum(1 for k in shared if not a[k] and b[k])
    lost = sum(1 for k in shared if a[k] and not b[k])
    return {"n": len(shared), "gained": gained, "lost": lost, "p": mcnemar(gained, lost)}


def cluster_permutation(pairs: list[tuple[str, bool, bool]], n_perm: int = 20000, seed: int = 0) -> float:
    """Two-sided paired permutation test that flips the before/after labels of a whole cluster at once.
    pairs = (cluster id, outcome before, outcome after). Exact when at most 16 clusters changed."""
    diff = defaultdict(int)
    for cid, before, after in pairs:
        diff[cid] += int(bool(after)) - int(bool(before))
    d = [v for v in diff.values() if v]
    if not d:
        return 1.0
    observed = abs(sum(d))
    if len(d) <= 16:
        signs = range(2 ** len(d))
        hits = sum(abs(sum(v if (mask >> i) & 1 else -v for i, v in enumerate(d))) >= observed for mask in signs)
        return hits / 2 ** len(d)
    rng = random.Random(seed)
    hits = sum(abs(sum(v if rng.random() < 0.5 else -v for v in d)) >= observed for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def paired_diff_ci(pairs: list[tuple[str, bool, bool]], n_boot: int = 2000, seed: int = 0) -> list[float]:
    """95% cluster bootstrap interval for the change in rate (after minus before)."""
    clusters = defaultdict(list)
    for cid, before, after in pairs:
        clusters[cid].append(int(bool(after)) - int(bool(before)))
    groups, rng = list(clusters.values()), random.Random(seed)
    if not groups:
        return [0.0, 0.0]
    means = []
    for _ in range(n_boot):
        picked = [v for g in rng.choices(groups, k=len(groups)) for v in g]
        means.append(sum(picked) / len(picked))
    means.sort()
    return [round(means[int(0.025 * n_boot)], 3), round(means[int(0.975 * n_boot) - 1], 3)]


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjustment; returns adjusted p-values in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted

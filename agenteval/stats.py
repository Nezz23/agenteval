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

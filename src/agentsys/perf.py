"""Performance engineering helpers: percentiles, load tests, model routing and trade-off plots."""
from __future__ import annotations

import asyncio
import re
import statistics
import time

from . import config


def pct(values, p: float) -> float:
    """Nearest-rank percentile (p in 0-100)."""
    v = sorted(values)
    if not v:
        return float("nan")
    k = max(0, min(len(v) - 1, int(round(p / 100 * len(v) + 0.5)) - 1))
    return v[k]


def latency_stats(ms: list[float]) -> dict:
    return {"n": len(ms), "p50_ms": round(pct(ms, 50)), "p95_ms": round(pct(ms, 95)), "max_ms": round(max(ms))
            if ms else None, "mean_ms": round(statistics.mean(ms)) if ms else None}


# ---------------------------------------------------------------- model routing
SIMPLE = re.compile(r"\b(where|track|status|eta|arriv|deliver|when)\b", re.I)
RISKY = re.compile(r"\b(refund|money back|chargeback|lawyer|legal|cancel|damaged|broken|complain)\b", re.I)


def route_model(message: str) -> str:
    """A cheap, deterministic router: small model for simple read-only lookups, default model for the rest.

    In production this is often a tiny classifier; the point is that it costs ~0 ms and $0.
    """
    if RISKY.search(message):
        return config.MODEL
    if SIMPLE.search(message) and len(message) < 160:
        return config.SMALL_MODEL
    return config.MODEL


# ---------------------------------------------------------------- load testing
async def _load(run_one, tasks, concurrency: int):
    sem = asyncio.Semaphore(concurrency)
    results = []

    async def worker(i, t):
        async with sem:
            t0 = time.perf_counter()
            try:
                tr = await run_one(t)
                err = None
            except Exception as e:  # noqa: BLE001
                tr, err = None, f"{type(e).__name__}: {e}"[:120]
            results.append({"i": i, "task": getattr(t, "id", str(t)), "latency_ms": (time.perf_counter() - t0) * 1000,
                            "trace": tr, "error": err,
                            "rate_limited": sum(1 for x in (tr.tool_log if tr else [])
                                                if not x["ok"] and "429" in str(x.get("error")))})

    t0 = time.perf_counter()
    await asyncio.gather(*(worker(i, t) for i, t in enumerate(tasks)))
    return results, (time.perf_counter() - t0)


def load_test(run_one, tasks, concurrency: int = 4) -> dict:
    """Run `tasks` through the async `run_one(task) -> Trace` with at most `concurrency` in flight.

    Returns throughput, latency percentiles, cost and how many carrier calls were rate-limited.
    """
    from .agent import _run_sync
    results, wall_s = _run_sync(_load(run_one, tasks, concurrency))
    ok = [r for r in results if r["error"] is None]
    lat = [r["latency_ms"] for r in ok]
    return {"concurrency": concurrency, "requests": len(results), "errors": len(results) - len(ok),
            "wall_s": round(wall_s, 2), "throughput_rps": round(len(results) / wall_s, 2) if wall_s else None,
            **{k: v for k, v in latency_stats(lat).items() if k != "n"},
            "carrier_429s": sum(r["rate_limited"] for r in results),
            "cost_usd": round(sum(r["trace"].cost_usd for r in ok), 4), "_results": results}


def pareto_plot(df, x="cost_per_task", y="p95_ms", quality="success", label="config", ax=None):
    """Scatter of configurations: cost on x, latency on y, bubble colour = success rate."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    sc = ax.scatter(df[x], df[y], c=df[quality], cmap="RdYlGn", vmin=0, vmax=1, s=160, edgecolor="k")
    for _, r in df.iterrows():
        ax.annotate(r[label], (r[x], r[y]), textcoords="offset points", xytext=(8, 4), fontsize=8)
    ax.set_xlabel(f"{x} (USD)")
    ax.set_ylabel(y)
    ax.set_title("Cost × latency × quality (colour = success rate)")
    plt.colorbar(sc, ax=ax, label=quality)
    return ax

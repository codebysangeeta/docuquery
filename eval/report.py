"""Turn evaluation records into the tables in results.md."""

from dataclasses import dataclass
from math import isnan

from eval.metrics import hit_rate, mean, mean_reciprocal_rank, percentile


@dataclass(slots=True)
class Record:
    """What happened to one question in one configuration."""

    config: str
    id: int
    question: str
    answerable: bool
    rank: int | None
    retrieval_seconds: float
    answer: str | None = None
    found: bool | None = None
    generation_seconds: float | None = None
    faithfulness: float | None = None
    correctness: float | None = None


def summary_table(records: list[Record], top_k: int) -> str:
    """One row per configuration."""
    header = [
        "Configuration", "Hit@1", "Hit@3", f"Hit@{top_k}", "MRR@10", "Faithfulness", "Correctness",
        "Missed answers", "Correct refusals", "Retrieval median", "Total median", "Total p95",
    ]  # fmt: skip
    rows = [_row(config, records, top_k) for config in dict.fromkeys(r.config for r in records)]
    return "\n".join(f"| {' | '.join(row)} |" for row in [header, ["---"] * len(header), *rows])


def _row(config: str, records: list[Record], top_k: int) -> list[str]:
    mine = [record for record in records if record.config == config]
    answerable = [record for record in mine if record.answerable]
    unanswerable = [record for record in mine if not record.answerable]
    ranks = [record.rank for record in answerable]
    totals = [
        record.retrieval_seconds + record.generation_seconds
        for record in mine
        if record.generation_seconds is not None
    ]
    return [
        config,
        *(_percent(hit_rate(ranks, k)) for k in (1, 3, top_k)),
        f"{mean_reciprocal_rank(ranks):.2f}",
        _percent(mean([r.faithfulness for r in answerable if r.faithfulness is not None])),
        _percent(mean([r.correctness for r in answerable if r.correctness is not None])),
        _count([record.found is False for record in answerable], bool(totals)),
        _count([record.found is False for record in unanswerable], bool(totals)),
        f"{percentile([r.retrieval_seconds for r in mine], 50):.2f} s",
        f"{percentile(totals, 50):.1f} s" if totals else "n/a",
        f"{percentile(totals, 95):.1f} s" if totals else "n/a",
    ]


def _percent(value: float) -> str:
    return "n/a" if isnan(value) else f"{value:.0%}"


def _count(flags: list[bool], known: bool) -> str:
    return f"{sum(flags)}/{len(flags)}" if known else "n/a"

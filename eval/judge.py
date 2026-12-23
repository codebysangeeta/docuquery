"""LLM-as-judge scoring of faithfulness and correctness."""

import json
import re
from dataclasses import dataclass

from docuquery.prompts import build_prompt
from docuquery.retriever import RetrievedChunk
from eval.cached_llm import CachedLLM
from eval.dataset import Item

CORRECTNESS = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

JUDGE_PROMPT = """You grade answers from a document question-answering system.

You get the passages the system saw, the question, a reference answer and the system's answer.

1. Faithfulness: split the system's answer into its separate factual claims. Count the claims, and \
count how many are directly supported by the passages. Use only the passages, not the reference \
answer or your own knowledge.
2. Correctness: compare the system's answer with the reference answer.
   - "correct": it states the key facts of the reference. Extra detail and other wording are fine.
   - "partial": it states some key facts but misses or blurs others.
   - "incorrect": it misses the key facts or contradicts the reference.

Reply with JSON only: {"claims": <int>, "supported": <int>, "correctness": "<label>"}"""


@dataclass(frozen=True, slots=True)
class Verdict:
    """Scores from 0 to 1. Faithfulness is None if the answer makes no factual claim."""

    faithfulness: float | None
    correctness: float


def judge(llm: CachedLLM, item: Item, answer: str, retrieved: list[RetrievedChunk]) -> Verdict:
    """Grade one answer."""
    prompt = (
        f"{build_prompt(item.question, retrieved)}\n\n"
        f"Reference answer: {item.answer}\n\nSystem's answer: {answer}"
    )
    return parse_verdict(llm.generate(JUDGE_PROMPT, prompt).text)


def parse_verdict(text: str) -> Verdict:
    """Read the judge's JSON, which may be wrapped in a code fence."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"The judge did not reply with JSON: {text[:200]!r}")
    data = json.loads(match.group())
    claims, supported = int(data["claims"]), int(data["supported"])
    if not 0 <= supported <= claims:
        raise ValueError(f"The judge's counts are inconsistent: {data}")
    return Verdict(supported / claims if claims else None, CORRECTNESS[data["correctness"]])

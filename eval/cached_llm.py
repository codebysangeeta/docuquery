"""An LLM wrapper that saves every reply, so an interrupted evaluation can resume."""

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from docuquery.llm import LLM, RateLimitError, UnavailableError

logger = logging.getLogger(__name__)

RETRY_WAITS = (10, 20, 40, 60)  # seconds; outlasts per-minute limits, but not daily ones


@dataclass(frozen=True, slots=True)
class Reply:
    """Reply text and how long the original request took."""

    text: str
    seconds: float


class CachedLLM:
    """Answers repeated requests from a file, and waits when the provider is busy."""

    def __init__(self, llm: LLM, path: Path) -> None:
        self._llm = llm
        self._path = path
        self._lock = Lock()
        self._replies: dict[str, Reply] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                self._replies[entry["key"]] = Reply(entry["text"], entry["seconds"])

    @property
    def name(self) -> str:
        return self._llm.name

    def generate(self, system: str, prompt: str) -> Reply:
        """Return the saved reply for this exact request, or make the request and save it."""
        key = hashlib.sha256("\0".join([self.name, system, prompt]).encode()).hexdigest()
        if key in self._replies:
            return self._replies[key]
        reply = self._request(system, prompt)
        with self._lock:
            self._replies[key] = reply
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as file:
                entry = {"key": key, "text": reply.text, "seconds": reply.seconds}
                file.write(json.dumps(entry) + "\n")
        return reply

    def _request(self, system: str, prompt: str) -> Reply:
        for wait in (*RETRY_WAITS, None):
            start = time.perf_counter()
            try:
                text = self._llm.generate(system, prompt)
                return Reply(text, time.perf_counter() - start)
            except (RateLimitError, UnavailableError) as error:
                if wait is None:
                    raise
                logger.info("%s Waiting %s s.", error, wait)
                time.sleep(wait)
        raise AssertionError("unreachable")

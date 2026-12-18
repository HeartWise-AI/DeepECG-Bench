"""The vendored ECG LLM judge and the calls to its language model.

``vendor/`` is HeartWise-AI/ECG_LLM_Judge @eeca37c, unchanged (see ``vendor/__init__.py``). Its module builds an API
client when it is imported, which needs ``FIREWORKS_API_KEY``. Offline scoring never calls the API (every extraction
and reading comes from the cache), so when no key is set the module is imported with a placeholder key that is removed
again right after the import.

Online calls (``Provider``) fill the cache for new answers: findings with the judge's own ``_extract_findings`` (its
prompt and fallbacks unchanged) and readings with ``chat_json`` at temperature 0. Service errors (HTTP 429 and 5xx) are
retried after a growing wait; any other error keeps the judge's own fallback, as in the published runs. The judge's
model is set with ``JUDGE_MODEL`` (published results: ``accounts/fireworks/models/minimax-m3``).
"""

from __future__ import annotations

import os
import threading
import time
from types import ModuleType
from typing import Any, Protocol

PUBLISHED_MODEL = "accounts/fireworks/models/minimax-m3"
_PLACEHOLDER_KEY = "offline-scoring-makes-no-api-calls"
_lock = threading.Lock()
_module: ModuleType | None = None


def judges_module() -> ModuleType:
    """The vendored ``judges`` module (imported once)."""
    global _module
    with _lock:
        if _module is None:
            placeholder = not os.environ.get("FIREWORKS_API_KEY")
            if placeholder:
                os.environ["FIREWORKS_API_KEY"] = _PLACEHOLDER_KEY
            try:
                from .vendor import judges

                _module = judges
            finally:
                if placeholder:
                    del os.environ["FIREWORKS_API_KEY"]
    return _module


def findings_prompt() -> str:
    """The system prompt of ``InterpretationJudge.evaluate``, read from the vendored source."""
    from pathlib import Path

    src = (Path(__file__).parent / "vendor" / "judges.py").read_text()
    start = src.index('system_prompt = """You are an expert ECG interpreter.') + len('system_prompt = """')
    return src[start : src.index('"""', start)]


class Provider(Protocol):
    """Calls the judge's language model. ``FireworksProvider`` is the published one; tests use a fake."""

    model: str

    def extract_findings(self, text: str) -> tuple[list[str], str | None]:
        """Findings of one text and the error of the first reply (None when it was valid JSON)."""
        ...

    def read(self, rt: str, question: str, answer: str) -> tuple[Any, str | None]:
        """Raw reading of one answer (a JSON object, or None) and the error (None when the call succeeded)."""
        ...


def _prompt(rt: str) -> str:
    """System prompt of a reader: the paper's readers (``rules``) or the longitudinal ones (``longitudinal``)."""
    from .rules import PROMPTS

    if rt in PROMPTS:
        return PROMPTS[rt]
    from .longitudinal import PROMPTS as LONGITUDINAL

    return LONGITUDINAL[rt]


def _is_service_error(err: str | None) -> bool:
    if err is None:
        return False
    code = err.split(" ")[-1]
    return err.endswith(" 429") or (code.isdigit() and code.startswith("5"))


class FireworksProvider:
    """The judge's own client (Fireworks API); needs ``FIREWORKS_API_KEY``."""

    def __init__(self, model: str | None = None, max_tries: int = 15) -> None:
        if not os.environ.get("FIREWORKS_API_KEY"):
            raise RuntimeError("set FIREWORKS_API_KEY to call the judge's model")
        os.environ["JUDGE_MODEL"] = model or os.environ.get("JUDGE_MODEL", PUBLISHED_MODEL)
        judges = judges_module()
        from .vendor import llm_client

        llm_client._client_instance = None  # the import may have built a client with the placeholder key
        self._judges = judges
        self._client = llm_client
        self.model = llm_client.get_client().default_model
        self.max_tries = max_tries
        self._state = threading.local()
        original = judges.chat_json

        def recording_chat_json(*a: Any, **k: Any) -> Any:
            try:
                return original(*a, **k)
            except Exception as e:
                code = getattr(getattr(e, "response", None), "status_code", None)
                self._state.error = f"{type(e).__name__}{'' if code is None else ' ' + str(code)}"
                raise

        judges.chat_json = recording_chat_json  # type: ignore[attr-defined]
        self._judge = judges.InterpretationJudge()
        self._prompt = findings_prompt()

    def extract_findings(self, text: str) -> tuple[list[str], str | None]:
        err: str | None = None
        findings: list[str] = []
        for k in range(self.max_tries):
            self._state.error = None
            findings = self._judge._extract_findings(text, self._prompt)
            err = self._state.error
            if not _is_service_error(err):
                break
            self._judge._extraction_cache.pop(str(text).strip(), None)
            time.sleep(min(90, 5 * 2**k))
        return list(findings), err

    def read(self, rt: str, question: str, answer: str) -> tuple[Any, str | None]:
        out, err = None, None
        for n in range(self.max_tries):
            self._state.error = None
            try:
                out = self._judges.chat_json(_prompt(rt), {"question": question, "answer": answer}, temperature=0.0)
            except Exception:
                out = None
            err = self._state.error
            if not _is_service_error(err):
                break
            time.sleep(min(90, 5 * 2**n))
        return out, err

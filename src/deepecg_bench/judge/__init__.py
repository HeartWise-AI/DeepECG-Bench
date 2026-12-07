"""Judge-based scoring of free-text answers (needs ``pip install deepecg-bench[judge]``).

Offline: ``score_answers`` scores answers from a judge cache (the credentialed package's ``results/judge`` has every
extraction and reading behind the published judge results). Online: ``fill`` calls the judge's model for answers the
cache does not cover (``FIREWORKS_API_KEY``). Rules: ``rules``; the vendored judge: ``vendor``.
"""

from .cache import JudgeCache
from .score import MissingJudgementsError, fill, questions, score_answers

__all__ = ["JudgeCache", "MissingJudgementsError", "fill", "questions", "score_answers"]

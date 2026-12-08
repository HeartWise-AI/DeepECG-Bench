"""
Core Judges Module for LLM-as-a-Judge Framework

This module implements deterministic-first, LLM-second judges for ECG interpretation evaluation.
Includes utilities for normalization, comparison, and scoring.
"""

import json
import os
import re
import math
from typing import Dict, List, Any, Optional, Set, Tuple, Protocol, Union
from dataclasses import dataclass
from pathlib import Path

# Import LLM client
try:
    from .llm_client import chat_json, get_client
except ImportError:
    from llm_client import chat_json, get_client

# Category weights for aggregation
CATEGORY_WEIGHTS = {
    "json_interpretation": 0.25,
    "interpretation": 0.20,
    "ecg_interval": 0.15,
    "lvef": 0.10,
    "classification": 0.10,
    "acs_severity": 0.05,
    "culprit_artery": 0.05,
    "afib_risk": 0.05,
    "urgency_assessment": 0.05,
    "structural_heart_disease": 0.05
}

# Tolerance values for numeric comparisons
TOLERANCES = {
    "HR": 5,      # Heart rate ±5 bpm
    "PR": 20,     # PR interval ±20 ms
    "QT": 20,     # QT interval ±20 ms
    "QTC": 20,    # QTc interval ±20 ms
    "LVEF": 5     # LVEF ±5%
}

@dataclass
class Verdict:
    """Structured verdict for each judge evaluation."""
    category: str
    score: float  # 0-1
    schema_valid: bool = True
    field_scores: Dict[str, float] = None
    diffs: Dict[str, Dict[str, Any]] = None
    hallucinations: List[str] = None
    rationale: str = ""

    def __post_init__(self):
        if self.field_scores is None:
            self.field_scores = {}
        if self.diffs is None:
            self.diffs = {}
        if self.hallucinations is None:
            self.hallucinations = []

class Judge(Protocol):
    """Protocol for judge implementations."""
    def evaluate(self, prediction: Any, ground_truth: Any, **kwargs) -> Verdict:
        """Evaluate prediction against ground truth."""
        ...

class JudgeRegistry:
    """Registry for judge implementations (alias to MetricRegistry for reuse)."""
    def __init__(self):
        self._judges: Dict[str, Judge] = {}

    def register(self, name: str, judge: Judge):
        """Register a judge implementation."""
        self._judges[name] = judge

    def get(self, name: str) -> Optional[Judge]:
        """Get a judge by name."""
        return self._judges.get(name)

    def list_judges(self) -> List[str]:
        """List all registered judges."""
        return list(self._judges.keys())

# Global registry instance
registry = JudgeRegistry()

# Load ECG ontology
def _load_ontology() -> Dict[str, Dict[str, List[str]]]:
    """Load ECG ontology from JSON file."""
    ontology_path = Path(__file__).parent / "ontology" / "ecg_ontology.json"
    try:
        with open(ontology_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Warning: ECG ontology not found at {ontology_path}")
        return {}

ONTOLOGY = _load_ontology()

# Convert ontology to synonyms format for _set_eq function
SYNONYMS = {"ecg_terms": ONTOLOGY}

# Common sentinel markers emitted by some models
SENTINEL_TOKENS = {"eot_id", "start", "end", "pad", "unk"}
SENTINEL_PATTERN = re.compile(r"<\|[^>\s]*>?")

INTERVAL_PATTERNS = {
    "heart_rate": [
        re.compile(r"(?:heart rate|hr)\s*(?:[:=]|is)?\s*(\d+(?:\.\d+)?)\s*(?:bpm|beats/min|beats per minute)?", re.IGNORECASE),
        re.compile(r"(\d+(?:\.\d+)?)\s*bpm", re.IGNORECASE),
    ],
    "pulse_rate": [
        re.compile(r"(?:pulse rate|prate)\s*(?:[:=]|is)?\s*(\d+(?:\.\d+)?)\s*(?:bpm|beats per minute)?", re.IGNORECASE)
    ],
    "pr_interval": [
        re.compile(r"(?:pr\s*(?:interval)?)\s*(?:[:=]|is)?\s*(\d+(?:\.\d+)?)\s*(?:ms|milliseconds)?", re.IGNORECASE)
    ],
    "qt_interval": [
        re.compile(r"(?:qt(?!c)\s*(?:interval)?)\s*(?:[:=]|is)?\s*(\d+(?:\.\d+)?)\s*(?:ms|milliseconds)?", re.IGNORECASE)
    ],
    "qtc_interval": [
        re.compile(r"(?:qtc(?:\s*\(fridericia\))?|fridericia\s*qt(?:c)?)\s*(?:[:=]|is)?\s*(\d+(?:\.\d+)?)\s*(?:ms|milliseconds)?", re.IGNORECASE)
    ]
}

INTERVAL_TOLERANCE_KEYS = {
    "heart_rate": "HR",
    "pulse_rate": "HR",
    "pr_interval": "PR",
    "qt_interval": "QT",
    "qtc_interval": "QTC"
}

def normalize_text(text: str) -> str:
    """Normalize text by stripping sentinels, collapsing whitespace, and lowercasing."""
    if not isinstance(text, str):
        return str(text)

    # Strip common sentinels
    sentinels = ["<|start|>", "<|end|>", "<|pad|>", "<|unk|>"]
    for sentinel in sentinels:
        text = text.replace(sentinel, "")

    # Collapse whitespace and lowercase
    text = re.sub(r'\s+', ' ', text.strip()).lower()
    return text

# Utility functions
def _normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    if not isinstance(text, str):
        return str(text)

    # Remove sentinel tokens and normalize whitespace
    text = re.sub(r'<[^>]+>', '', text)  # Remove XML-like tags
    text = re.sub(r'\s+', ' ', text)     # Collapse whitespace
    text = text.strip().lower()

    return text

def _safe_json(text: str) -> Optional[Dict[str, Any]]:
    """Safely parse JSON from text."""
    if not isinstance(text, str):
        return None

    try:
        # Try to extract JSON from text if it's embedded
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        return json.loads(text)
    except (json.JSONDecodeError, AttributeError):
        return None

def _set_eq(pred_set: Set[str], gt_set: Set[str], synonyms: Dict[str, List[str]]) -> bool:
    """Check set equivalence with synonym support."""
    if pred_set == gt_set:
        return True

    # Expand sets with synonyms
    pred_expanded = set(pred_set)
    gt_expanded = set(gt_set)

    for term in pred_set:
        for category, syn_dict in synonyms.items():
            if not isinstance(syn_dict, dict):
                continue
            for canonical, syns in syn_dict.items():
                if isinstance(syns, list) and (term in syns or term == canonical):
                    pred_expanded.add(canonical)
                    pred_expanded.update(syns)

    for term in gt_set:
        for category, syn_dict in synonyms.items():
            if not isinstance(syn_dict, dict):
                continue
            for canonical, syns in syn_dict.items():
                if isinstance(syns, list) and (term in syns or term == canonical):
                    gt_expanded.add(canonical)
                    gt_expanded.update(syns)

    return pred_expanded == gt_expanded

def _within(pred_val: float, gt_val: float, tolerance: float) -> bool:
    """Check if prediction is within tolerance of ground truth."""
    return abs(pred_val - gt_val) <= tolerance

def _jaccard_similarity(set1: Set[str], set2: Set[str]) -> float:
    """Calculate Jaccard similarity between two sets."""
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0

    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union > 0 else 0.0


def _strip_sentinel_markers(text: str) -> str:
    """Remove inline sentinel tokens like <|eot_id from text."""
    if not isinstance(text, str):
        return text
    return SENTINEL_PATTERN.sub(" ", text)


def _tokenize_text(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric tokens."""
    if not text:
        return []

    cleaned = _strip_sentinel_markers(text)
    tokens = [token for token in re.findall(r"[a-z0-9']+", cleaned.lower()) if token]
    return [token for token in tokens if token not in SENTINEL_TOKENS]


def _extract_binary_label(text: str) -> Tuple[Optional[str], str]:
    """Extract leading yes/no or abnormal/normal label and return remaining detail text."""
    if not text:
        return None, ""

    match = re.match(r"^(yes|no|abnormal|normal|borderline)\b", text.strip())
    if not match:
        return None, text

    label = match.group(1)
    # Normalize abnormal/normal/borderline to yes/no for comparison
    if label in ("abnormal", "borderline"):
        label = "yes"
    elif label == "normal":
        label = "no"
    detail = text[match.end():]
    # Strip leading punctuation/whitespace and common boilerplate
    detail = detail.lstrip(" -:;,.\t")
    detail = re.sub(r"^ecg\s*[;:,]?\s*", "", detail, flags=re.IGNORECASE)
    detail = re.sub(r"^pathological\s+findings\s*[;:,]?\s*", "", detail, flags=re.IGNORECASE)
    detail = re.sub(r"^minor\s+findings\s*[;:,]?\s*", "", detail, flags=re.IGNORECASE)
    detail = re.sub(r"^borderline\s+abnormalities\s*[;:,]?\s*", "", detail, flags=re.IGNORECASE)
    detail = re.sub(r"^abnormalities\s*[;:,]?\s*", "", detail, flags=re.IGNORECASE)
    detail = _strip_sentinel_markers(detail)
    return label, detail.strip()


def _extract_lvef_value(text: str) -> Optional[float]:
    """Extract numeric LVEF value from free text."""
    if not isinstance(text, str):
        return None

    cleaned = _strip_sentinel_markers(text)
    # Normalise whitespace for easier matching
    cleaned = re.sub(r"\s+", " ", cleaned)

    patterns = [
        re.compile(r"(?:lvef|ef|ejection fraction)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%?", re.IGNORECASE),
        re.compile(r"left ventricular ejection fraction[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%?", re.IGNORECASE),
        re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\b", re.IGNORECASE)
    ]

    for pattern in patterns:
        match = pattern.search(cleaned)
        if match:
            try:
                return float(match.group(1))
            except (TypeError, ValueError):
                continue

    return None


def _extract_lvef_numeric(data: Any) -> Tuple[Optional[float], str]:
    """Attempt to extract an LVEF value from arbitrary structured or textual input."""
    if data is None:
        return None, "missing"

    if isinstance(data, (int, float)):
        return float(data), "numeric"

    if isinstance(data, dict):
        if "lvef" in data:
            value, source = _extract_lvef_numeric(data["lvef"])
            if value is not None:
                return value, "dict:lvef"
        for key, value in data.items():
            # Prefer keys referencing ejection fraction
            key_lower = str(key).lower()
            if any(term in key_lower for term in ["lvef", "ejection fraction", "ef"]):
                val, source = _extract_lvef_numeric(value)
                if val is not None:
                    return val, f"dict:{key}"
            if isinstance(value, (int, float)):
                return float(value), f"dict:{key}"
            if isinstance(value, str):
                extracted = _extract_lvef_value(value)
                if extracted is not None:
                    return extracted, f"dict:{key}"
            elif isinstance(value, (dict, list)):
                val, source = _extract_lvef_numeric(value)
                if val is not None:
                    return val, source
        return None, "dict"

    if isinstance(data, list):
        for idx, item in enumerate(data):
            val, source = _extract_lvef_numeric(item)
            if val is not None:
                return val, f"list[{idx}]"
        return None, "list"

    if isinstance(data, str):
        parsed = _safe_json(data)
        if isinstance(parsed, dict):
            val, source = _extract_lvef_numeric(parsed)
            if val is not None:
                return val, source
        extracted = _extract_lvef_value(data)
        if extracted is not None:
            return extracted, "text"
        return None, "text"

    return None, "unknown"


def _coerce_numeric(value: Any) -> Optional[float]:
    """Attempt to coerce arbitrary values to float."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = _strip_sentinel_markers(value)
        cleaned = cleaned.strip()
        # Try direct float conversion
        try:
            return float(cleaned)
        except ValueError:
            match = re.search(r"(-?\d+(?:\.\d+)?)", cleaned)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    return None
    return None


def _extract_interval_text(text: str) -> Dict[str, float]:
    """Extract interval measurements from free text."""
    if not isinstance(text, str):
        return {}

    cleaned = _strip_sentinel_markers(text)
    cleaned = re.sub(r"\s+", " ", cleaned)

    results: Dict[str, float] = {}
    for field, patterns in INTERVAL_PATTERNS.items():
        for pattern in patterns:
            match = pattern.search(cleaned)
            if match:
                if field == "heart_rate":
                    start = match.start()
                    context = cleaned[max(0, start - 4):start].lower()
                    if "at " in context:
                        continue
                try:
                    results[field] = float(match.group(1))
                    break
                except (TypeError, ValueError):
                    continue
    return results


def _extract_interval_dict(data: Any) -> Dict[str, float]:
    """Normalize various data formats into interval measurement dict."""
    if data is None:
        return {}

    if isinstance(data, dict):
        result: Dict[str, float] = {}
        for key, value in data.items():
            key_lower = str(key).lower()
            if key_lower in INTERVAL_PATTERNS:
                numeric = _coerce_numeric(value)
                if numeric is not None:
                    result[key_lower] = numeric
                    continue
            if isinstance(value, (dict, list, str)):
                extracted = _extract_interval_dict(value)
                for sub_key, sub_val in extracted.items():
                    result.setdefault(sub_key, sub_val)
        return result

    if isinstance(data, list):
        result: Dict[str, float] = {}
        for item in data:
            extracted = _extract_interval_dict(item)
            for key, value in extracted.items():
                result.setdefault(key, value)
        return result

    if isinstance(data, str):
        parsed = _safe_json(data)
        if isinstance(parsed, dict):
            return _extract_interval_dict(parsed)
        return _extract_interval_text(data)

    return {}

# Deterministic Judges
class JSONInterpretationJudge:
    """Judge for JSON interpretation tasks with schema validation."""

    def __init__(self):
        self.schema_path = Path(__file__).parent / "schemas" / "json_interpretation.schema.json"
        self.schema = self._load_schema()

    def _load_schema(self) -> Optional[Dict[str, Any]]:
        """Load JSON schema for validation."""
        try:
            with open(self.schema_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Warning: JSON schema not found at {self.schema_path}")
            return None

    def evaluate(self, prediction: Any, ground_truth: Any, **kwargs) -> Verdict:
        """Evaluate JSON interpretation prediction."""
        pred_json = _safe_json(prediction) if isinstance(prediction, str) else prediction
        gt_json = _safe_json(ground_truth) if isinstance(ground_truth, str) else ground_truth

        if not isinstance(pred_json, dict) or not isinstance(gt_json, dict):
            return Verdict(
                category="json_interpretation",
                score=0.0,
                schema_valid=False,
                rationale="Invalid JSON format"
            )

        # Schema validation
        schema_valid = True
        if self.schema:
            try:
                import jsonschema
                jsonschema.validate(pred_json, self.schema)
            except ImportError:
                print("Warning: jsonschema not available, skipping validation")
            except jsonschema.ValidationError:
                schema_valid = False

        field_scores = {}
        diffs = {}
        total_score = 0.0
        field_count = 0

        # Evaluate each field
        for field, gt_value in gt_json.items():
            if field not in pred_json:
                field_scores[field] = 0.0
                diffs[field] = {"pred": None, "gt": gt_value, "error": "missing"}
                total_score += 0.0
                field_count += 1
                continue

            pred_value = pred_json[field]
            field_score, diff = self._evaluate_field(field, pred_value, gt_value)
            field_scores[field] = field_score
            if diff:
                diffs[field] = diff
            total_score += field_score
            field_count += 1

        # Penalty for extra keys
        extra_keys = set(pred_json.keys()) - set(gt_json.keys())
        if extra_keys:
            penalty = min(0.1 * len(extra_keys), 0.2)  # Max 20% penalty
            total_score = max(0.0, total_score - penalty)

        overall_score = total_score / field_count if field_count > 0 else 0.0

        return Verdict(
            category="json_interpretation",
            score=overall_score,
            schema_valid=schema_valid,
            field_scores=field_scores,
            diffs=diffs,
            rationale=f"Schema valid: {schema_valid}, Fields: {field_count}, Extra keys: {len(extra_keys)}"
        )

    def _evaluate_field(self, field: str, pred_value: Any, gt_value: Any) -> Tuple[float, Optional[Dict]]:
        """Evaluate a single field."""
        if isinstance(gt_value, (int, float)) and isinstance(pred_value, (int, float)):
            # Numeric field
            if field in ["heart_rate", "pulse_rate", "heart_rate_bpm"]:
                tolerance = TOLERANCES["HR"]
            elif field in ["pr_interval", "pr_interval_ms"]:
                tolerance = TOLERANCES["PR"]
            elif field in ["qt_interval", "qt_interval_ms"]:
                tolerance = TOLERANCES["QT"]
            elif field in ["qtc_interval", "qtc_interval_ms", "qtc_ms"]:
                tolerance = TOLERANCES["QTC"]
            elif field in ["lvef", "lvef_percent"]:
                tolerance = TOLERANCES["LVEF"]
            else:
                tolerance = 0  # Exact match

            abs_err = abs(float(pred_value) - float(gt_value))
            within_tol = _within(pred_value, gt_value, tolerance)
            diff_info = {
                "pred": float(pred_value),
                "gt": float(gt_value),
                "abs_err": abs_err,
                "tolerance": tolerance,
                "within_tolerance": within_tol
            }

            if within_tol:
                return 1.0, diff_info
            return 0.0, diff_info

        elif isinstance(gt_value, str) and isinstance(pred_value, str):
            # String field
            if pred_value.lower() == gt_value.lower():
                return 1.0, None
            # Partial credit for borderline/pathological confusion (both are "abnormal")
            abnormal_set = {"borderline", "pathological", "abnormal"}
            if pred_value.lower() in abnormal_set and gt_value.lower() in abnormal_set:
                return 0.5, {"pred": pred_value, "gt": gt_value, "partial": "both_abnormal"}
            return 0.0, {"pred": pred_value, "gt": gt_value}

        elif isinstance(gt_value, bool) and isinstance(pred_value, bool):
            # Boolean field
            if pred_value == gt_value:
                return 1.0, None
            else:
                return 0.0, {"pred": pred_value, "gt": gt_value}

        elif isinstance(gt_value, list) and isinstance(pred_value, list):
            # List field - set comparison with F1 partial credit
            pred_set = set(str(x).lower() for x in pred_value)
            gt_set = set(str(x).lower() for x in gt_value)

            if _set_eq(pred_set, gt_set, ONTOLOGY):
                return 1.0, None

            # Partial credit via F1 with ontology-aware matching
            tp = 0
            for p in pred_set:
                for g in gt_set:
                    if p == g:
                        tp += 1
                        break
                    # Check ontology synonyms
                    matched = False
                    for cat, syn_dict in ONTOLOGY.items():
                        if not isinstance(syn_dict, dict):
                            continue
                        for canonical, syns in syn_dict.items():
                            all_t = [canonical.lower()] + [s.lower() for s in syns]
                            if p in all_t and g in all_t:
                                matched = True
                                break
                        if matched:
                            break
                    if matched:
                        tp += 1
                        break

            precision = tp / len(pred_set) if pred_set else 0
            recall = tp / len(gt_set) if gt_set else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            if f1 >= 1.0:
                return 1.0, None
            diff = {"pred": pred_value, "gt": gt_value, "f1": round(f1, 3)}
            return round(f1, 3), diff

        else:
            # Type mismatch or other
            return 0.0, {"pred": pred_value, "gt": gt_value, "error": "type_mismatch"}

class ECGIntervalJudge:
    """Judge for ECG interval measurements."""

    def evaluate(self, prediction: Any, ground_truth: Any, **kwargs) -> Verdict:
        """Evaluate ECG interval predictions."""
        pred_intervals = _extract_interval_dict(prediction)
        gt_intervals = _extract_interval_dict(ground_truth)

        if not pred_intervals and not gt_intervals:
            # Neither has intervals — check text equality as fallback
            pred_text = str(prediction).strip().lower()
            gt_text = str(ground_truth).strip().lower()
            if pred_text == gt_text:
                return Verdict(
                    category="ecg_interval",
                    score=1.0,
                    rationale="No interval values but texts match"
                )
            return Verdict(
                category="ecg_interval",
                score=0.0,
                rationale="Missing interval values in both"
            )
        if not pred_intervals or not gt_intervals:
            return Verdict(
                category="ecg_interval",
                score=0.0,
                rationale="Missing interval values"
            )

        field_scores = {}
        diffs = {}
        total_score = 0.0
        valid_fields = 0

        intervals = ["heart_rate", "pulse_rate", "pr_interval", "qt_interval", "qtc_interval"]

        for interval in intervals:
            if interval in gt_intervals and interval in pred_intervals:
                gt_val = gt_intervals[interval]
                pred_val = pred_intervals[interval]

                tolerance_key = INTERVAL_TOLERANCE_KEYS.get(interval)
                tolerance = TOLERANCES.get(tolerance_key, 0) if tolerance_key else 0
                within_tol = _within(pred_val, gt_val, tolerance)
                error = abs(float(pred_val) - float(gt_val))
                diff_entry = {
                    "pred": float(pred_val),
                    "gt": float(gt_val),
                    "abs_err": error,
                    "tolerance": tolerance,
                    "within_tolerance": within_tol
                }

                diffs[interval] = diff_entry

                if within_tol:
                    field_scores[interval] = 1.0
                    total_score += 1.0
                else:
                    field_scores[interval] = 0.0
                valid_fields += 1

        if valid_fields == 0:
            return Verdict(
                category="ecg_interval",
                score=0.0,
                rationale="No overlapping interval measurements"
            )

        overall_score = total_score / valid_fields

        return Verdict(
            category="ecg_interval",
            score=overall_score,
            field_scores=field_scores,
            diffs=diffs,
            rationale=f"Evaluated {valid_fields} intervals"
        )

class LVEFJudge:
    """Judge for left ventricular ejection fraction."""

    def evaluate(self, prediction: Any, ground_truth: Any, **kwargs) -> Verdict:
        """Evaluate LVEF prediction."""
        pred_lvef, pred_source = _extract_lvef_numeric(prediction)
        gt_lvef, gt_source = _extract_lvef_numeric(ground_truth)

        if pred_lvef is None or gt_lvef is None:
            rationale = "Missing LVEF values"
            rationale += f" (pred source: {pred_source}, gt source: {gt_source})"
            return Verdict(
                category="lvef",
                score=0.0,
                rationale=rationale
            )

        # Score calculation with bands
        tolerance_5 = TOLERANCES["LVEF"]
        tolerance_10 = tolerance_5 * 2

        abs_error = abs(pred_lvef - gt_lvef)

        if abs_error <= tolerance_5:
            score = 1.0
        elif abs_error <= tolerance_10:
            score = 0.7  # Partial credit
        else:
            score = max(0.0, 1.0 - (abs_error - tolerance_10) / 20)  # Gradual penalty

        diffs = {
            "lvef": {
                "pred": pred_lvef,
                "gt": gt_lvef,
                "abs_err": abs_error,
                "tolerance_5": tolerance_5,
                "tolerance_10": tolerance_10,
                "pred_source": pred_source,
                "gt_source": gt_source
            }
        }

        source_note = f" (pred source: {pred_source}, gt source: {gt_source})"

        return Verdict(
            category="lvef",
            score=score,
            field_scores={"lvef": score},
            diffs=diffs,
            rationale=f"LVEF error: {abs_error:.1f}%" + source_note
        )

class ClassificationJudge:
    """Judge for classification tasks."""

    def evaluate(self, prediction: Any, ground_truth: Any, **kwargs) -> Verdict:
        """Evaluate classification prediction."""
        # Handle different input types
        if isinstance(prediction, dict):
            pred_text = str(prediction)
        elif isinstance(prediction, list):
            pred_text = " ".join(str(item) for item in prediction)
        else:
            pred_text = str(prediction)

        if isinstance(ground_truth, dict):
            gt_text = str(ground_truth)
        elif isinstance(ground_truth, list):
            gt_text = " ".join(str(item) for item in ground_truth)
        else:
            gt_text = str(ground_truth)

        pred_normalized = normalize_text(pred_text)
        gt_normalized = normalize_text(gt_text)

        # Exact match
        if pred_normalized == gt_normalized:
            return Verdict(
                category="classification",
                score=1.0,
                rationale="Exact match"
            )

        # Check with synonyms for near-exact phrasing
        pred_words = set(pred_normalized.split())
        gt_words = set(gt_normalized.split())
        if _set_eq(pred_words, gt_words, SYNONYMS):
            return Verdict(
                category="classification",
                score=1.0,
                rationale="Match with synonyms"
            )

        # Examine leading yes/no labels for binary questions
        pred_label, pred_details = _extract_binary_label(pred_normalized)
        gt_label, gt_details = _extract_binary_label(gt_normalized)

        if pred_label and gt_label:
            if pred_label != gt_label:
                return Verdict(
                    category="classification",
                    score=0.0,
                    diffs={"classification": {"pred": prediction, "gt": ground_truth}},
                    rationale="Binary answer mismatch (yes/no disagreement)"
                )

            pred_detail_tokens = set(_tokenize_text(pred_details)) - {"yes", "no"}
            gt_detail_tokens = set(_tokenize_text(gt_details)) - {"yes", "no"}
            detail_similarity = _jaccard_similarity(pred_detail_tokens, gt_detail_tokens)

            if not pred_detail_tokens and not gt_detail_tokens:
                return Verdict(
                    category="classification",
                    score=1.0,
                    rationale="Binary answer match without additional findings"
                )

            if detail_similarity >= 0.95:
                return Verdict(
                    category="classification",
                    score=1.0,
                    rationale=f"Binary answer and descriptive details match ({detail_similarity:.2f})"
                )

            if detail_similarity >= 0.75:
                return Verdict(
                    category="classification",
                    score=0.8,
                    rationale=f"Binary answer match with strong detail agreement ({detail_similarity:.2f})"
                )

            if detail_similarity >= 0.4:
                return Verdict(
                    category="classification",
                    score=0.5,
                    rationale=f"Binary answer match with partial detail overlap ({detail_similarity:.2f})"
                )

            if detail_similarity > 0.0:
                return Verdict(
                    category="classification",
                    score=0.2,
                    rationale=f"Binary answer match but limited detail agreement ({detail_similarity:.2f})"
                )

            return Verdict(
                category="classification",
                score=0.3,
                diffs={"classification": {"pred": prediction, "gt": ground_truth}},
                rationale="Binary answer correct but descriptive findings diverge"
            )

        # Fallback: compare token overlap for non-binary responses
        pred_tokens = set(_tokenize_text(pred_normalized))
        gt_tokens = set(_tokenize_text(gt_normalized))
        token_similarity = _jaccard_similarity(pred_tokens, gt_tokens)
        if token_similarity >= 0.7:
            return Verdict(
                category="classification",
                score=0.7,
                rationale=f"High lexical overlap ({token_similarity:.2f})"
            )
        if token_similarity >= 0.4:
            return Verdict(
                category="classification",
                score=0.4,
                rationale=f"Moderate lexical overlap ({token_similarity:.2f})"
            )

        return Verdict(
            category="classification",
            score=0.0,
            diffs={"classification": {"pred": prediction, "gt": ground_truth}},
            rationale="No match"
        )

# LLM-assisted Judges
class InterpretationJudge:
    """LLM-assisted judge for interpretation tasks."""

    def __init__(self):
        self.client = get_client()
        self._extraction_cache: Dict[str, List[str]] = {}

    def evaluate(self, prediction: Any, ground_truth: Any, **kwargs) -> Verdict:
        """Evaluate interpretation using LLM."""
        try:
            system_prompt = """You are an expert ECG interpreter. Extract the key findings from the given interpretation text and return them as a JSON list of specific ECG findings.

Return only a JSON array of strings, where each string is a specific ECG finding using the exact terminology from the ECG patterns list. Be specific about lead locations and types.

Available ECG patterns include:
- Rhythm: Sinusal, Sinus tachycardia, Sinus bradycardia, Regular, Monomorph, Afib, Atrial flutter, Ventricular tachycardia, Bradycardia, Atrial tachycardia, Supraventricular tachycardia, Junctional rhythm, etc.
- Pacing: Ventricular paced, Atrial paced, Dual-chamber paced, LV pacing (use these for any pacemaker findings)
- Conduction: Left bundle branch block, Right bundle branch block, 1st degree AV block, etc.
- Chamber: Left ventricular hypertrophy, Right ventricular hypertrophy, Left atrial enlargement, etc.
- Infarct/Ischemia: ST elevation (anterior - V3-V4), ST elevation (septal - V1-V2), Q wave (inferior - II, III, aVF), etc.
- Other: T wave inversion (inferior - II, III, aVF), Low voltage, Early repolarization, etc.

Example:
Input: "The ECG shows sinus tachycardia with ST elevation in leads V1-V4"
Output: ["Sinusal", "ST elevation (septal - V1-V2)"]

Input: "Yes - Q wave(s) present"
Output: ["Q wave (inferior - II, III, aVF)"]"""

            # Extract findings from prediction and ground truth
            pred_findings = self._extract_findings(prediction, system_prompt)
            gt_findings = self._extract_findings(ground_truth, system_prompt)

            if not pred_findings and not gt_findings:
                # Both empty: use text similarity as fallback
                from difflib import SequenceMatcher
                sim = SequenceMatcher(None,
                                      str(prediction).strip().lower(),
                                      str(ground_truth).strip().lower()).ratio()
                return Verdict(
                    category="interpretation",
                    score=sim,
                    rationale=f"Both extractions empty – text similarity fallback ({sim:.3f})"
                )
            if not pred_findings or not gt_findings:
                # One side extracted, other didn't: partial credit via text similarity
                from difflib import SequenceMatcher
                sim = SequenceMatcher(None,
                                      str(prediction).strip().lower(),
                                      str(ground_truth).strip().lower()).ratio()
                score = sim * 0.5  # Discount since one side failed
                return Verdict(
                    category="interpretation",
                    score=score,
                    rationale=f"Partial extraction failure – text similarity fallback ({sim:.3f} * 0.5)"
                )

            # Calculate F1 score with semantic matching
            pred_set = set(pred_findings)
            gt_set = set(gt_findings)

            # Direct matches
            tp = len(pred_set.intersection(gt_set))
            fp = len(pred_set - gt_set)
            fn = len(gt_set - pred_set)

            # Semantic matches using ontology
            semantic_tp = 0
            for pred_term in pred_set:
                for gt_term in gt_set:
                    if self._semantic_match(pred_term, gt_term):
                        semantic_tp += 1
                        break

            # Use semantic matches for partial credit
            if semantic_tp > tp:
                tp = semantic_tp

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            # Check for critical unsupported claims
            critical_penalty = self._check_critical_claims(pred_findings, gt_findings)
            final_score = max(0.0, f1 - critical_penalty)

            diffs = {
                "findings": {
                    "pred": list(pred_set),
                    "gt": list(gt_set),
                    "missing": list(gt_set - pred_set),
                    "spurious": list(pred_set - gt_set)
                }
            }

            return Verdict(
                category="interpretation",
                score=final_score,
                field_scores={"f1": f1, "precision": precision, "recall": recall},
                diffs=diffs,
                rationale=f"F1: {f1:.3f}, Penalty: {critical_penalty:.1f}"
            )

        except Exception as e:
            return Verdict(
                category="interpretation",
                score=0.0,
                rationale=f"LLM evaluation failed: {str(e)}"
            )

    def _extract_findings(self, text: str, system_prompt: str) -> List[str]:
        """Extract findings using LLM with caching and deterministic temperature."""
        cache_key = str(text).strip()
        if cache_key in self._extraction_cache:
            return self._extraction_cache[cache_key]
        try:
            result = chat_json(system_prompt, {"text": str(text)}, temperature=0.0)
            findings = result if isinstance(result, list) else []
            self._extraction_cache[cache_key] = findings
            return findings
        except Exception as e:
            # Fallback: try to extract JSON array from raw response via regex
            raw = str(e)
            match = re.search(r"\[.*?\]", raw, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group())
                    if isinstance(parsed, list):
                        findings = [str(x) for x in parsed]
                        self._extraction_cache[cache_key] = findings
                        return findings
                except json.JSONDecodeError:
                    pass
            # Second fallback: deterministic semicolon-based extraction
            findings = self._deterministic_extract(str(text).strip())
            self._extraction_cache[cache_key] = findings
            return findings

    @staticmethod
    def _deterministic_extract(text: str) -> List[str]:
        """Deterministic fallback: extract findings from semicolon-separated ECG text."""
        findings = []
        # Strip common prefixes
        for prefix in ["Yes - ", "No - ", "Abnormal ECG; ", "Normal ECG; ",
                        "Borderline ECG; ", "Abnormal ECG", "Normal ECG",
                        "Borderline ECG"]:
            if text.lower().startswith(prefix.lower()):
                text = text[len(prefix):].strip()
                break
        # Split on semicolons
        parts = [p.strip() for p in text.split(";") if p.strip()]
        for part in parts:
            # Skip pure HR parts
            if re.match(r"^(?:HR|Heart rate)\s*[:=]?\s*\d", part, re.IGNORECASE):
                continue
            # Skip warning/artifact lines
            if part.startswith("---") or part.startswith("***") or \
               part.lower().startswith("summary:") or \
               part.lower().startswith("lead(s) unsuitable") or \
               "report made without knowing" in part.lower() or \
               "data quality may affect" in part.lower():
                continue
            # Strip HR suffix from rhythm descriptions
            part = re.sub(r"\s*\(HR:\s*[\d.]+\s*bpm\)\s*$", "", part).strip()
            # Strip trailing period (e.g. "Sinus rhythm." -> "Sinus rhythm")
            part = part.rstrip(".")
            # Skip empty/trivial
            if not part or part.lower() in ("abnormal ecg", "normal ecg",
                                             "borderline ecg", "pathological findings",
                                             "pathological findings:"):
                continue
            findings.append(part)
        return findings

    @staticmethod
    def _normalize_term(t: str) -> str:
        """Normalize whitespace and punctuation for matching."""
        return re.sub(r"\s+", " ", t.lower().strip())

    def _semantic_match(self, pred_term: str, gt_term: str) -> bool:
        """Check if two terms are semantically similar using ontology."""
        pred_lower = self._normalize_term(pred_term)
        gt_lower = self._normalize_term(gt_term)

        # Direct match
        if pred_lower == gt_lower:
            return True

        # Check ontology for semantic matches
        for category, terms in ONTOLOGY.items():
            if category == "critical_labels":
                continue

            for canonical, synonyms in terms.items():
                all_terms = [self._normalize_term(canonical)] + [self._normalize_term(s) for s in synonyms]

                if pred_lower in all_terms and gt_lower in all_terms:
                    return True

        # Simple keyword matching
        pred_words = set(pred_lower.split())
        gt_words = set(gt_lower.split())

        # If they share significant keywords
        if len(pred_words.intersection(gt_words)) >= 2:
            return True

        return False

    def _check_critical_claims(self, pred_findings: List[str], gt_findings: List[str]) -> float:
        """Check for unsupported critical claims."""
        critical_labels = ONTOLOGY.get("critical_labels", [])
        pred_critical = [f for f in pred_findings if f in critical_labels]
        gt_critical = [f for f in gt_findings if f in critical_labels]

        unsupported_critical = set(pred_critical) - set(gt_critical)
        return 0.1 * len(unsupported_critical)  # 10% penalty per unsupported critical claim

# Category-specific judges
class CategoryJudge:
    """Base class for category-specific judges."""

    def __init__(self, category: str):
        self.category = category
        self.client = get_client()

    def evaluate(self, prediction: Any, ground_truth: Any, **kwargs) -> Verdict:
        """Evaluate category-specific prediction."""
        try:
            system_prompt = f"""You are an expert ECG interpreter. Classify the given interpretation into the {self.category} category.

Return only a JSON object with the classification result."""

            pred_class = self._classify(prediction, system_prompt)
            gt_class = self._classify(ground_truth, system_prompt)

            if pred_class == gt_class:
                score = 1.0
            else:
                score = 0.0

            return Verdict(
                category=f"category_{self.category}",
                score=score,
                diffs={"classification": {"pred": pred_class, "gt": gt_class}},
                rationale=f"Category: {self.category}"
            )

        except Exception as e:
            return Verdict(
                category=f"category_{self.category}",
                score=0.0,
                rationale=f"Classification failed: {str(e)}"
            )

    def _classify(self, text: str, system_prompt: str) -> str:
        """Classify text using LLM."""
        try:
            result = chat_json(system_prompt, {"text": str(text)}, temperature=0.0)
            return str(result.get("classification", ""))
        except Exception:
            return ""

# Localization judges
class LocalizationJudge:
    """Judge for localization tasks."""

    def __init__(self, localization_type: str):
        self.localization_type = localization_type
        self.client = get_client()

    def evaluate(self, prediction: Any, ground_truth: Any, **kwargs) -> Verdict:
        """Evaluate localization prediction."""
        try:
            system_prompt = f"""You are an expert ECG interpreter. Extract the leads involved in {self.localization_type} from the given interpretation.

Return only a JSON array of lead names (e.g., ["V1", "V2", "V3"])."""

            pred_leads = self._extract_leads(prediction, system_prompt)
            gt_leads = self._extract_leads(ground_truth, system_prompt)

            if not pred_leads or not gt_leads:
                return Verdict(
                    category=f"localization_{self.localization_type}",
                    score=0.0,
                    rationale="Failed to extract leads"
                )

            pred_set = set(pred_leads)
            gt_set = set(gt_leads)

            jaccard = _jaccard_similarity(pred_set, gt_set)

            diffs = {
                "leads": {
                    "pred": list(pred_set),
                    "gt": list(gt_set),
                    "missing": list(gt_set - pred_set),
                    "spurious": list(pred_set - gt_set)
                }
            }

            return Verdict(
                category=f"localization_{self.localization_type}",
                score=jaccard,
                diffs=diffs,
                rationale=f"Jaccard similarity: {jaccard:.3f}"
            )

        except Exception as e:
            return Verdict(
                category=f"localization_{self.localization_type}",
                score=0.0,
                rationale=f"Localization evaluation failed: {str(e)}"
            )

    def _extract_leads(self, text: str, system_prompt: str) -> List[str]:
        """Extract leads using LLM."""
        try:
            result = chat_json(system_prompt, {"text": str(text)}, temperature=0.0)
            if isinstance(result, list):
                return result
            return []
        except Exception:
            return []

# Register all judges
def register_judges():
    """Register all available judges."""
    # Deterministic judges
    registry.register("json_interpretation_judge", JSONInterpretationJudge())
    registry.register("ecg_interval_judge", ECGIntervalJudge())
    registry.register("lvef_judge", LVEFJudge())
    registry.register("classification_judge", ClassificationJudge())

    # LLM-assisted judges
    registry.register("interpretation_judge", InterpretationJudge())

    # Category judges
    categories = ["rhythm", "infarct_ischemia", "conduction", "chamber", "pericarditis", "other"]
    for category in categories:
        registry.register(f"category_{category}", CategoryJudge(category))

    # Localization judges
    localizations = ["st_elevation", "st_depression", "q_wave", "t_wave"]
    for loc in localizations:
        registry.register(f"localization_{loc}", LocalizationJudge(loc))

    # Specialized judges
    registry.register("acs_severity_judge", ClassificationJudge())
    registry.register("culprit_artery_judge", ClassificationJudge())
    registry.register("afib_risk_judge", ClassificationJudge())
    registry.register("urgency_assessment_judge", ClassificationJudge())

# Initialize judges
register_judges()

def aggregate_scores(per_cat: Dict[str, float]) -> float:
    """Aggregate scores using category weights."""
    total_weighted_score = 0.0
    total_weight = 0.0

    for category, score in per_cat.items():
        weight = CATEGORY_WEIGHTS.get(category, 0.1)  # Default weight
        total_weighted_score += score * weight
        total_weight += weight

    return total_weighted_score / total_weight if total_weight > 0 else 0.0

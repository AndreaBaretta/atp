from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field


REPEATED_WHITESPACE = re.compile(r"\s+")
TRAILING_NOISE = re.compile(r"(?:(?:^|\n)\s*--\s*EOF\s*$)+", re.MULTILINE)
IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*")
MATH_SYMBOL_RE = re.compile(r"[∀∃→↔≤≥=+\-*/^]")


def is_missing_text(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def collapse_whitespace(text: str | None) -> str | None:
    if is_missing_text(text):
        return None
    if not isinstance(text, str):
        text = str(text)
    stripped = text.strip()
    if not stripped:
        return ""
    return REPEATED_WHITESPACE.sub(" ", stripped)


def normalize_linebreaks(text: str | None) -> str | None:
    if is_missing_text(text):
        return None
    if not isinstance(text, str):
        text = str(text)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def canonicalize_proof_text(text: str | None) -> str | None:
    normalized = normalize_linebreaks(text)
    if normalized is None:
        return None
    normalized = TRAILING_NOISE.sub("", normalized).strip()
    return collapse_whitespace(normalized)


def canonicalize_lean_text(text: str | None) -> str | None:
    normalized = normalize_linebreaks(text)
    if normalized is None:
        return None
    lines = [REPEATED_WHITESPACE.sub(" ", line.strip()) for line in normalized.split("\n")]
    return "\n".join(line for line in lines if line != "").strip()


def hash_canonical_text(*parts: str | None) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update((part or "").encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def safe_list(value: Any) -> list[Any]:
    if is_missing_text(value):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes, dict)):
        converted = value.tolist()
        if isinstance(converted, list):
            return converted
        return [converted]
    return [value]


def token_count(text: str | None) -> int:
    if is_missing_text(text) or not text:
        return 0
    if not isinstance(text, str):
        text = str(text)
    return len(text.split())


def identifier_overlap_score(left: str | None, right: str | None) -> float | None:
    if is_missing_text(left) or is_missing_text(right) or not left or not right:
        return None
    if not isinstance(left, str):
        left = str(left)
    if not isinstance(right, str):
        right = str(right)
    left_ids = set(IDENTIFIER_RE.findall(left.lower()))
    right_ids = set(IDENTIFIER_RE.findall(right.lower()))
    if not left_ids and not right_ids:
        return 0.0
    return len(left_ids & right_ids) / max(len(left_ids | right_ids), 1)


def math_symbol_density(text: str | None) -> float:
    if is_missing_text(text) or not text:
        return 0.0
    if not isinstance(text, str):
        text = str(text)
    return len(MATH_SYMBOL_RE.findall(text)) / max(len(text), 1)


def count_goals(text: str | None) -> int:
    if is_missing_text(text) or not text:
        return 0
    if not isinstance(text, str):
        text = str(text)
    return max(1, sum(1 for line in text.split("\n") if "⊢" in line))


def context_size(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, list):
        return len(value)
    if isinstance(value, dict):
        return len(value)
    if isinstance(value, str):
        lines = [line for line in value.split("\n") if line.strip()]
        return len(lines)
    return 1


class CanonicalTheorem(BaseModel):
    theorem_id: str
    source_name: str
    source_version: str
    split: str | None = None
    repo: str | None = None
    repo_commit: str | None = None
    lean_version: str | None = None
    mathlib_commit: str | None = None
    file_path: str | None = None
    namespace: str | None = None
    decl_name: str | None = None
    formal_statement_raw: str
    formal_statement_canonical: str
    proof_raw: str | None = None
    proof_canonical: str | None = None
    imports: list[str] = Field(default_factory=list)
    has_proof: bool = False
    nl_statement: str | None = None
    nl_proof: str | None = None
    informal_tags: list[str] = Field(default_factory=list)
    source_problem_id: str | None = None
    dependency_count: int | None = None
    premise_count: int | None = None
    tactic_count: int | None = None
    max_goals: int | None = None
    statement_token_len: int | None = None
    proof_token_len: int | None = None
    domain_tags: list[str] = Field(default_factory=list)
    tactic_rarity_mean: float | None = None
    tactic_rarity_max: float | None = None
    nl_formal_gap_score: float | None = None
    proof_replayable: bool | None = None
    empirical_solve_prior: float | None = None
    difficulty_static: float | None = None
    difficulty_empirical: float | None = None
    difficulty_total: float | None = None


class CanonicalProofStep(BaseModel):
    step_id: str
    theorem_id: str
    step_idx: int
    goal_before: str | None = None
    local_context_before: str | list[str] | None = None
    tactic: str | None = None
    goal_after: str | None = None
    error_type: str | None = None
    used_premises: list[str] = Field(default_factory=list)
    retrieved_premises: list[str] = Field(default_factory=list)
    is_success: bool = True
    goal_token_len: int | None = None
    context_size: int | None = None
    used_premise_count: int | None = None
    retrieved_premise_count: int | None = None
    tactic_rarity: float | None = None
    branching_proxy: float | None = None


class CanonicalAttempt(BaseModel):
    attempt_id: str
    theorem_id: str
    run_id: str | None = None
    search_algo: str | None = None
    solved: bool | None = None
    expansions: int | None = None
    unique_states: int | None = None
    max_depth: int | None = None
    wall_time_s: float | None = None
    reward_total: float | None = None
    trajectory_ref: str | None = None


THEOREM_COLUMNS = list(CanonicalTheorem.model_fields.keys())
PROOF_STEP_COLUMNS = list(CanonicalProofStep.model_fields.keys())
ATTEMPT_COLUMNS = list(CanonicalAttempt.model_fields.keys())


def validate_records(records: Iterable[dict[str, Any]], model: type[BaseModel]) -> list[dict[str, Any]]:
    return [model.model_validate(_sanitize_value(record)).model_dump() for record in records]


def _sanitize_value(value: Any) -> Any:
    if is_missing_text(value):
        return None
    if isinstance(value, dict):
        return {key: _sanitize_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_value(item) for item in value]
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return _sanitize_value(value.tolist())
    return value


def dataframe_from_records(records: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(records)
    for column in columns:
        if column not in frame.columns:
            frame[column] = None
    return frame[columns]


def normalized_ratio(value: float, low: float, high: float) -> float:
    if math.isclose(high, low):
        return 0.0
    return min(1.0, max(0.0, (value - low) / (high - low)))

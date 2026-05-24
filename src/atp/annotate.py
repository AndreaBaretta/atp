from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from atp.config import AnnotateConfig
from atp.normalize import context_size, count_goals, identifier_overlap_score, is_missing_text, math_symbol_density, safe_list, token_count


def _normalize_series(series: pd.Series) -> pd.Series:
    values = series.fillna(0.0).astype(float)
    low = values.min()
    high = values.max()
    if high == low:
        return pd.Series([0.0] * len(values), index=series.index)
    return (values - low) / (high - low)


def _compute_tactic_rarity(proof_steps: pd.DataFrame) -> pd.Series:
    tactics = proof_steps["tactic"].fillna("")
    counts = Counter(tactics.tolist())
    return tactics.map(lambda tactic: 0.0 if tactic == "" else 1.0 / counts[tactic])


def _tag_domains(row: pd.Series, rules: dict[str, list[str]]) -> list[str]:
    haystack_parts = [
        str(row.get("namespace") or ""),
        " ".join(str(item) for item in safe_list(row.get("imports"))),
        str(row.get("formal_statement_canonical") or ""),
    ]
    haystack = " ".join(haystack_parts).lower()
    tags: list[str] = []
    for label, keywords in rules.items():
        if any(keyword.lower() in haystack for keyword in keywords):
            tags.append(label)
    return tags


def _nl_formal_gap(nl_statement: str | None, formal_statement: str | None) -> float | None:
    if is_missing_text(nl_statement) or not nl_statement:
        return None
    if not isinstance(nl_statement, str):
        nl_statement = str(nl_statement)
    formal = formal_statement or ""
    if not isinstance(formal, str):
        formal = str(formal)
    len_ratio = abs(token_count(nl_statement) - token_count(formal)) / max(token_count(formal), 1)
    density_gap = abs(math_symbol_density(nl_statement) - math_symbol_density(formal))
    overlap = identifier_overlap_score(nl_statement, formal)
    overlap_penalty = 1.0 - (overlap or 0.0)
    mismatch = 0.0
    nl_lower = nl_statement.lower()
    formal_lower = formal.lower()
    for left, right in [("for all", "∀"), ("there exists", "∃"), ("if and only if", "↔")]:
        mismatch += float((left in nl_lower) != (right in formal_lower or left in formal_lower))
    score = (len_ratio * 0.35) + (density_gap * 0.25) + (overlap_penalty * 0.25) + (mismatch * 0.15)
    return min(1.0, max(0.0, score))


class CurriculumAnnotator:
    """Deterministic feature computation for curriculum-aware theorem datasets.

    The static difficulty features mirror the high-level data-hardness ideas used
    in Formal Mathematics Statement Curriculum Learning, while the placeholder
    empirical fields leave room for later LeanProgress-style proof-progress
    estimates once search logs are available.
    """

    def annotate_steps(self, theorems_df: pd.DataFrame, proof_steps_df: pd.DataFrame, config: AnnotateConfig) -> pd.DataFrame:
        frame = proof_steps_df.copy()
        if frame.empty:
            for column in ["goal_token_len", "context_size", "used_premise_count", "retrieved_premise_count", "tactic_rarity", "branching_proxy"]:
                if column not in frame.columns:
                    frame[column] = pd.Series(dtype=float)
            return frame

        frame["goal_token_len"] = frame["goal_before"].map(token_count)
        frame["context_size"] = frame["local_context_before"].map(context_size)
        frame["used_premise_count"] = frame["used_premises"].map(lambda items: len(safe_list(items)))
        frame["retrieved_premise_count"] = frame["retrieved_premises"].map(lambda items: len(safe_list(items)))
        frame["tactic_rarity"] = _compute_tactic_rarity(frame)
        frame["branching_proxy"] = (
            _normalize_series(frame["context_size"])
            + _normalize_series(frame["retrieved_premise_count"])
            + _normalize_series(frame["tactic_rarity"])
        ) / 3.0
        return frame

    def annotate_theorems(self, theorems_df: pd.DataFrame, proof_steps_df: pd.DataFrame, config: AnnotateConfig) -> pd.DataFrame:
        frame = theorems_df.copy()
        frame["statement_token_len"] = frame["formal_statement_canonical"].map(token_count)
        frame["proof_token_len"] = frame["proof_canonical"].map(token_count)
        frame["proof_replayable"] = frame["proof_replayable"].where(frame["proof_replayable"].notna(), frame["has_proof"])
        frame["domain_tags"] = frame.apply(lambda row: _tag_domains(row, config.domain_rules), axis=1)
        frame["nl_formal_gap_score"] = frame.apply(
            lambda row: _nl_formal_gap(row.get("nl_statement"), row.get("formal_statement_canonical")),
            axis=1,
        )
        frame["empirical_solve_prior"] = None
        frame["difficulty_empirical"] = None

        if proof_steps_df.empty:
            frame["tactic_count"] = frame.get("tactic_count", 0).fillna(0)
            frame["premise_count"] = frame.get("premise_count", 0).fillna(0)
            frame["dependency_count"] = frame.get("dependency_count", 0).fillna(frame["imports"].map(len))
            frame["max_goals"] = frame.get("max_goals", 0).fillna(0)
            frame["tactic_rarity_mean"] = 0.0
            frame["tactic_rarity_max"] = 0.0
        else:
            grouped = proof_steps_df.groupby("theorem_id", dropna=False)
            step_stats = grouped.agg(
                tactic_count=("step_id", "count"),
                premise_count=("used_premise_count", "sum"),
                dependency_count=("retrieved_premise_count", "sum"),
                max_goals=("goal_after", lambda values: max(count_goals(value) for value in values) if len(values) else 0),
                tactic_rarity_mean=("tactic_rarity", "mean"),
                tactic_rarity_max=("tactic_rarity", "max"),
                goal_context_complexity=("branching_proxy", "mean"),
            )
            frame = frame.drop(
                columns=[column for column in step_stats.columns if column in frame.columns],
                errors="ignore",
            ).merge(step_stats, left_on="theorem_id", right_index=True, how="left")

        frame["dependency_count"] = frame["dependency_count"].fillna(frame["imports"].map(len))
        frame["premise_count"] = frame["premise_count"].fillna(0)
        frame["tactic_count"] = frame["tactic_count"].fillna(0)
        frame["max_goals"] = frame["max_goals"].fillna(0)
        frame["tactic_rarity_mean"] = frame["tactic_rarity_mean"].fillna(0.0)
        frame["tactic_rarity_max"] = frame["tactic_rarity_max"].fillna(0.0)
        frame["goal_context_complexity"] = frame.get("goal_context_complexity", pd.Series([0.0] * len(frame))).fillna(0.0)

        proof_length_component = _normalize_series(frame["tactic_count"])
        premise_dependency_component = (_normalize_series(frame["premise_count"]) + _normalize_series(frame["dependency_count"])) / 2.0
        tactic_rarity_component = _normalize_series(frame["tactic_rarity_mean"] + frame["tactic_rarity_max"])
        goal_context_component = (_normalize_series(frame["max_goals"]) + _normalize_series(frame["goal_context_complexity"])) / 2.0
        statement_proof_component = (_normalize_series(frame["statement_token_len"]) + _normalize_series(frame["proof_token_len"])) / 2.0
        nl_gap_component = frame["nl_formal_gap_score"].fillna(0.0)

        weights = config.weights.model_dump()
        total_scores: list[float] = []
        for index, row in frame.iterrows():
            weighted_parts = [
                ("proof_length", float(proof_length_component.loc[index])),
                ("premise_dependency", float(premise_dependency_component.loc[index])),
                ("tactic_rarity", float(tactic_rarity_component.loc[index])),
                ("goal_context_complexity", float(goal_context_component.loc[index])),
                ("statement_proof_length", float(statement_proof_component.loc[index])),
            ]
            if pd.notna(row["nl_formal_gap_score"]):
                weighted_parts.append(("nl_formal_gap", float(nl_gap_component.loc[index])))
            weight_sum = sum(weights[name] for name, _ in weighted_parts)
            score = sum(weights[name] * value for name, value in weighted_parts) / weight_sum
            total_scores.append(score)
        frame["difficulty_static"] = total_scores
        frame["difficulty_total"] = frame["difficulty_static"]
        return frame


def annotation_summary(theorems_df: pd.DataFrame, proof_steps_df: pd.DataFrame) -> dict[str, Any]:
    return {
        "theorem_rows": int(len(theorems_df)),
        "proof_step_rows": int(len(proof_steps_df)),
        "source_counts": theorems_df["source_name"].value_counts(dropna=False).to_dict() if not theorems_df.empty else {},
        "difficulty_mean": float(theorems_df["difficulty_total"].mean()) if "difficulty_total" in theorems_df and not theorems_df.empty else 0.0,
    }

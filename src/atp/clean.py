from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from atp.config import CleanConfig, SplitConfig
from atp.normalize import canonicalize_lean_text, canonicalize_proof_text, collapse_whitespace, hash_canonical_text

REQUIRED_THEOREM_FIELDS = ["theorem_id", "source_name", "source_version", "formal_statement_raw", "formal_statement_canonical"]


def canonicalize_theorems(theorems: pd.DataFrame) -> pd.DataFrame:
    frame = theorems.copy()
    frame["formal_statement_canonical"] = frame["formal_statement_raw"].map(canonicalize_lean_text)
    frame["proof_canonical"] = frame["proof_raw"].map(canonicalize_proof_text)
    for column in ["namespace", "decl_name", "repo", "repo_commit", "file_path", "nl_statement", "nl_proof"]:
        if column in frame.columns:
            frame[column] = frame[column].map(collapse_whitespace)
    frame["formal_statement_hash"] = frame["formal_statement_canonical"].map(lambda value: hash_canonical_text(value))
    return frame


def drop_missing_required(theorems: pd.DataFrame) -> pd.DataFrame:
    frame = theorems.copy()
    for field in REQUIRED_THEOREM_FIELDS:
        frame = frame[frame[field].notna()]
        frame = frame[frame[field] != ""]
    return frame.reset_index(drop=True)


def deduplicate_theorems(theorems: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = theorems.copy()

    def identity_key(row: pd.Series) -> str:
        if row.get("source_name") == "lean_workbook" and row.get("source_problem_id"):
            return f"workbook::{row['source_problem_id']}"
        if row.get("source_name") == "lean_dojo_v2":
            return f"lean::{row.get('repo_commit')}::{row.get('file_path')}::{row.get('decl_name')}"
        return f"generic::{row.get('formal_statement_hash')}"

    frame["identity_key"] = frame.apply(identity_key, axis=1)
    duplicates = frame[frame.duplicated(subset=["identity_key"], keep="first")].copy()
    if not duplicates.empty:
        duplicates["duplicate_reason"] = "identity_key"
    deduped = frame.drop_duplicates(subset=["identity_key"], keep="first").reset_index(drop=True)
    return deduped.drop(columns=["identity_key"]), duplicates.drop(columns=["identity_key"]) if not duplicates.empty else duplicates


class DeterministicSplitStrategy:
    def assign_splits(self, theorems_df: pd.DataFrame, config: SplitConfig) -> pd.DataFrame:
        frame = theorems_df.loc[:, ~theorems_df.columns.duplicated()].copy()
        if frame.empty:
            frame["split"] = pd.Series(dtype=object)
            return frame
        frame["split"] = frame.apply(lambda row: self._assign_row(row, config), axis=1)
        return frame

    def _assign_row(self, row: pd.Series, config: SplitConfig) -> str:
        existing_split = row.get("split")
        if config.preserve_source_splits and existing_split in {"train", "validation", "valid", "test", "test_hard", "valid_in_distribution"}:
            if existing_split == "validation":
                return "valid_in_distribution"
            if existing_split == "valid":
                return "valid_in_distribution"
            return str(existing_split)
        if row.get("source_name") == "lean_dojo_v2":
            namespace = row.get("namespace") or ""
            top_level = namespace.split(".")[0] if namespace else str(row.get("file_path") or "unknown")
            group = f"{row.get('repo_commit')}::{top_level}"
        else:
            family = ",".join(sorted(row.get("informal_tags") or []))
            group = f"{row.get('source_name')}::{family or row.get('source_problem_id') or row.get('theorem_id')}"
        hashed = int(hashlib.md5(group.encode("utf-8")).hexdigest(), 16) % 10_000
        ratio = hashed / 10_000.0
        if ratio < config.train_fraction:
            return "train"
        if ratio < config.train_fraction + config.valid_fraction:
            return "valid_in_distribution"
        return "test_hard"


def clean_and_deduplicate(theorems: pd.DataFrame, proof_steps: pd.DataFrame, config: CleanConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = canonicalize_theorems(theorems)
    if config.drop_missing_required:
        frame = drop_missing_required(frame)

    replay_mask = ~(
        (frame["source_name"] == "lean_dojo_v2")
        & frame.get("proof_replayable", pd.Series([None] * len(frame))).eq(False)
        & frame.get("source_name", pd.Series(dtype=str)).notna()
    )
    frame = frame[replay_mask].reset_index(drop=True)

    deduped, duplicates = deduplicate_theorems(frame)
    valid_theorem_ids = set(deduped["theorem_id"].tolist())
    cleaned_steps = proof_steps[proof_steps["theorem_id"].isin(valid_theorem_ids)].reset_index(drop=True)
    return deduped, cleaned_steps, duplicates.reset_index(drop=True)

"""Data loading, Banking77 canonicalization, and leakage-free split preparation.

Combines:
1. PolyAI Banking77 (English, 77 intents, official train/test split; train further
   stratified into train/val with fixed seed so test is never touched during tuning).
2. AmharicBanking-300 (Curated Amharic Ethiopic + code-switched dataset mapped 1-to-1
   to Banking77 intents with pre-assigned leakage-free train/val/test splits).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    AMHARIC_DATASET_PATH,
    CACHE_DIR,
    FAQ_KB_PATH,
    INTENT_POLICY_PATH,
    RANDOM_SEED,
    RED_TEAM_PATH,
)
from src.language_utils import normalize_for_matching


@dataclass
class BankingDatasetBundle:
    """Container holding all leakage-free train/val/test splits and reference tables."""

    en_train: pd.DataFrame
    en_val: pd.DataFrame
    en_test: pd.DataFrame
    am_train: pd.DataFrame
    am_val: pd.DataFrame
    am_test: pd.DataFrame
    intent_names: List[str]
    intent_policy: Dict[str, Dict[str, Any]]
    faq_kb: List[Dict[str, Any]]
    red_team_suite: List[Dict[str, Any]]

    @property
    def bilingual_train(self) -> pd.DataFrame:
        return pd.concat([self.en_train, self.am_train], ignore_index=True)

    @property
    def bilingual_val(self) -> pd.DataFrame:
        return pd.concat([self.en_val, self.am_val], ignore_index=True)

    @property
    def bilingual_test(self) -> pd.DataFrame:
        return pd.concat([self.en_test, self.am_test], ignore_index=True)


def load_intent_policy(path: Path = INTENT_POLICY_PATH) -> Dict[str, Dict[str, Any]]:
    """Load the 77-intent risk tier and mandatory escalation policy."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return raw["intents"]


def load_faq_kb(path: Path = FAQ_KB_PATH) -> List[Dict[str, Any]]:
    """Load bilingual (EN/AM) FAQ knowledge base."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_red_team_suite(path: Path = RED_TEAM_PATH) -> List[Dict[str, Any]]:
    """Load bilingual red-team adversarial and benign-control suite."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _canonical_intent_lookup(policy: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    """Map lowercased / punctuation-stripped intent names back to canonical policy keys."""
    lookup: Dict[str, str] = {}
    for canonical in policy:
        lookup[canonical] = canonical
        lookup[canonical.lower()] = canonical
        lookup[canonical.lower().rstrip("?")] = canonical
    return lookup


def canonicalize_intent(label: str, lookup: Dict[str, str]) -> str:
    """Resolve minor Banking77 casing/punctuation differences across dataset mirrors."""
    if label in lookup:
        return lookup[label]
    key = label.strip().lower().rstrip("?")
    if key in lookup:
        return lookup[key]
    raise KeyError(f"Unknown Banking77 intent label: {label!r}")


def load_amharic_dataset(
    path: Path = AMHARIC_DATASET_PATH,
    policy: Dict[str, Dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Load the curated AmharicBanking-300 dataset and validate against Banking77 policy."""
    policy = policy or load_intent_policy()
    lookup = _canonical_intent_lookup(policy)

    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item["intent"] = canonicalize_intent(item["intent"], lookup)
            item["language"] = "am" if item["script"] == "ethiopic" else "am_en"
            item["source"] = "amharic_banking_300"
            item["risk_tier"] = policy[item["intent"]]["risk_tier"]
            item["requires_escalation"] = bool(policy[item["intent"]]["mandatory_escalation"])
            records.append(item)

    df = pd.DataFrame(records)
    return df


def _load_banking77_from_hf(policy: Dict[str, Dict[str, Any]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Download/cache official Banking77 dataset via HuggingFace `datasets`."""
    from datasets import load_dataset

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    train_cache = CACHE_DIR / "banking77_train.parquet"
    test_cache = CACHE_DIR / "banking77_test.parquet"

    if train_cache.exists() and test_cache.exists():
        return pd.read_parquet(train_cache), pd.read_parquet(test_cache)

    lookup = _canonical_intent_lookup(policy)
    last_error: Exception | None = None
    ds = None
    for hf_name in ("PolyAI/banking77", "mteb/banking77", "legacy-datasets/banking77"):
        try:
            ds = load_dataset(hf_name)
            break
        except Exception as exc:  # pragma: no cover
            last_error = exc

    if ds is None:
        raise RuntimeError(
            f"Could not load Banking77 from HuggingFace ({last_error}). "
            "Check internet connectivity or populate data/cache/banking77_*.parquet."
        )

    def _to_df(split_name: str) -> pd.DataFrame:
        split_ds = ds[split_name]
        # Handle both ClassLabel integer labels and string label_text columns
        label_feature = split_ds.features.get("label")
        has_int2str = hasattr(label_feature, "int2str")
        has_label_text = "label_text" in split_ds.column_names

        rows = []
        for idx, row in enumerate(split_ds):
            if has_label_text:
                raw_label = str(row["label_text"])
            elif has_int2str:
                raw_label = str(label_feature.int2str(row["label"]))
            else:
                raw_label = str(row["label"])
            intent = canonicalize_intent(raw_label, lookup)
            rows.append(
                {
                    "id": f"b77_{split_name}_{idx:05d}",
                    "text": str(row["text"]).strip(),
                    "intent": intent,
                    "script": "latin_english",
                    "language": "en",
                    "source": "banking77",
                    "risk_tier": policy[intent]["risk_tier"],
                    "requires_escalation": bool(policy[intent]["mandatory_escalation"]),
                }
            )
        return pd.DataFrame(rows)

    train_df = _to_df("train")
    test_df = _to_df("test")

    # Deduplicate exact normalized texts across train/test to guarantee zero leakage
    train_norm = set(train_df["text"].map(normalize_for_matching))
    test_df = test_df[~test_df["text"].map(normalize_for_matching).isin(train_norm)].reset_index(drop=True)

    try:
        train_df.to_parquet(train_cache, index=False)
        test_df.to_parquet(test_cache, index=False)
    except Exception:
        # Parquet engine optional; skip cache write cleanly if pyarrow/fastparquet absent
        pass

    return train_df, test_df


def load_all_datasets(
    val_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
    max_en_train: int | None = None,
    max_en_test: int | None = None,
) -> BankingDatasetBundle:
    """Load Banking77 + AmharicBanking-300 with leakage-free train/val/test splits."""
    policy = load_intent_policy()
    faq_kb = load_faq_kb()
    red_team = load_red_team_suite()
    am_df = load_amharic_dataset(policy=policy)

    en_train_full, en_test = _load_banking77_from_hf(policy)

    # Remove exact duplicates within English training set before stratified split
    en_train_full = en_train_full.drop_duplicates(
        subset=["text"], keep="first"
    ).reset_index(drop=True)

    en_train, en_val = train_test_split(
        en_train_full,
        test_size=val_ratio,
        stratify=en_train_full["intent"],
        random_state=seed,
    )
    en_train = en_train.reset_index(drop=True)
    en_val = en_val.reset_index(drop=True)

    if max_en_train is not None and len(en_train) > max_en_train:
        en_train, _ = train_test_split(
            en_train,
            train_size=max_en_train,
            stratify=en_train["intent"],
            random_state=seed,
        )
        en_train = en_train.reset_index(drop=True)

    if max_en_test is not None and len(en_test) > max_en_test:
        en_test, _ = train_test_split(
            en_test,
            train_size=max_en_test,
            stratify=en_test["intent"],
            random_state=seed,
        )
        en_test = en_test.reset_index(drop=True)

    am_train = am_df[am_df["split"] == "train"].reset_index(drop=True)
    am_val = am_df[am_df["split"] == "val"].reset_index(drop=True)
    am_test = am_df[am_df["split"] == "test"].reset_index(drop=True)

    # Assert zero leakage on Amharic splits
    verify_no_split_leakage(am_train, am_val, am_test, name="AmharicBanking-300")
    verify_no_split_leakage(en_train, en_val, en_test, name="Banking77")

    intent_names = sorted(policy.keys())
    return BankingDatasetBundle(
        en_train=en_train,
        en_val=en_val,
        en_test=en_test,
        am_train=am_train,
        am_val=am_val,
        am_test=am_test,
        intent_names=intent_names,
        intent_policy=policy,
        faq_kb=faq_kb,
        red_team_suite=red_team,
    )


def verify_no_split_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    name: str = "dataset",
) -> None:
    """Raise ValueError if normalized utterances overlap across train/val/test."""
    train_set = set(train_df["text"].map(normalize_for_matching))
    val_set = set(val_df["text"].map(normalize_for_matching))
    test_set = set(test_df["text"].map(normalize_for_matching))

    tv = train_set & val_set
    tt = train_set & test_set
    vt = val_set & test_set
    if tv or tt or vt:
        raise ValueError(
            f"Data leakage detected in {name}: "
            f"train∩val={len(tv)}, train∩test={len(tt)}, val∩test={len(vt)}"
        )

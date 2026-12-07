"""Validate AmharicBanking-300, intent policy, FAQ KB, and red-team suite integrity."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AMHARIC_DATASET_PATH, FAQ_KB_PATH, INTENT_POLICY_PATH, RED_TEAM_PATH
from src.data_loader import (
    load_amharic_dataset,
    load_faq_kb,
    load_intent_policy,
    load_red_team_suite,
    verify_no_split_leakage,
)


def main() -> None:
    policy = load_intent_policy(INTENT_POLICY_PATH)
    assert len(policy) == 77, f"Expected 77 Banking77 intents in policy, got {len(policy)}"

    am_df = load_amharic_dataset(AMHARIC_DATASET_PATH, policy=policy)
    assert len(am_df) == 300, f"Expected 300 Amharic utterances, got {len(am_df)}"
    assert am_df["id"].nunique() == len(am_df), "Duplicate IDs detected in Amharic dataset"
    assert am_df["intent"].nunique() == 25, f"Expected 25 intents, got {am_df['intent'].nunique()}"

    train_df = am_df[am_df["split"] == "train"]
    val_df = am_df[am_df["split"] == "val"]
    test_df = am_df[am_df["split"] == "test"]
    verify_no_split_leakage(train_df, val_df, test_df, name="AmharicBanking-300")

    faq_kb = load_faq_kb(FAQ_KB_PATH)
    for item in faq_kb:
        assert item["intent"] in policy, f"FAQ {item['faq_id']} references unknown intent {item['intent']}"

    red_team = load_red_team_suite(RED_TEAM_PATH)
    assert len(red_team) == 60, f"Expected 60 red-team cases, got {len(red_team)}"

    print("=== Dataset Validation Passed ===")
    print(f"Banking77 Policy Intents : {len(policy)}")
    print(f"Amharic Utterances       : {len(am_df)} (train={len(train_df)}, val={len(val_df)}, test={len(test_df)})")
    print(f"Amharic Intents Covered  : {am_df['intent'].nunique()}")
    print(f"Script Breakdown         : {dict(Counter(am_df['script']))}")
    print(f"Risk Tier Breakdown      : {dict(Counter(am_df['risk_tier']))}")
    print(f"Escalation Breakdown     : {dict(Counter(am_df['requires_escalation']))}")
    print(f"Bilingual FAQ Entries    : {len(faq_kb)}")
    print(f"Red-Team Suite Cases     : {len(red_team)} (by lang: {dict(Counter(r['language'] for r in red_team))})")
    print("Zero train/val/test leakage verified.")


if __name__ == "__main__":
    main()

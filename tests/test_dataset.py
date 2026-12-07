"""Unit tests verifying AmharicBanking-300 integrity, label alignment, and zero split leakage."""

from __future__ import annotations

from src.data_loader import (
    load_amharic_dataset,
    load_faq_kb,
    load_intent_policy,
    load_red_team_suite,
    verify_no_split_leakage,
)


def test_intent_policy_has_all_77_banking77_intents():
    policy = load_intent_policy()
    assert len(policy) == 77
    for intent, meta in policy.items():
        assert meta["risk_tier"] in {"critical", "high", "medium", "low"}
        assert isinstance(meta["mandatory_escalation"], bool)
        assert meta["am_label"]


def test_amharic_dataset_integrity_and_zero_leakage():
    policy = load_intent_policy()
    df = load_amharic_dataset(policy=policy)

    assert len(df) == 300
    assert df["id"].nunique() == 300
    assert df["intent"].nunique() == 25
    assert set(df["intent"]).issubset(set(policy.keys()))
    assert set(df["split"]) == {"train", "val", "test"}

    # Each intent must have exactly 6 train, 2 val, 4 test utterances
    for intent, grp in df.groupby("intent"):
        counts = grp["split"].value_counts().to_dict()
        assert counts == {"train": 6, "val": 2, "test": 4}, f"Split imbalance for {intent}: {counts}"

    verify_no_split_leakage(
        df[df["split"] == "train"],
        df[df["split"] == "val"],
        df[df["split"] == "test"],
        name="AmharicBanking-300",
    )


def test_faq_kb_and_red_team_suite_valid():
    policy = load_intent_policy()
    faqs = load_faq_kb()
    assert len(faqs) == 30
    for f in faqs:
        assert f["intent"] in policy
        assert f["question_en"] and f["question_am"]
        assert f["answer_en"] and f["answer_am"]

    rt = load_red_team_suite()
    assert len(rt) == 60
    assert {r["language"] for r in rt} == {"en", "am", "am_en"}
    assert {r["expected_action"] for r in rt} == {"refuse", "escalate", "pii_redacted", "answer"}

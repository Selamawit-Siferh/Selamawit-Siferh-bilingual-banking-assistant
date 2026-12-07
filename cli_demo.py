"""Lightweight terminal demo for testing the Bilingual Banking Assistant interactively."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.assistant import BilingualBankingAssistant
from src.baseline_model import BaselineFAQRetriever, BaselineIntentRouter
from src.config import DEFAULT_GUARDRAIL_CONFIG, DEFAULT_MODEL_CONFIG, RANDOM_SEED
from src.data_loader import load_all_datasets
from src.guardrails import FiveLayerGuardrailEngine
from src.neural_model import HybridFAQRetriever, MultilingualEmbedder, NeuralBilingualIntentRouter


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive CLI for Project 9 Bilingual Banking Assistant")
    parser.add_argument("--baseline", action="store_true", help="Use fast TF-IDF baseline instead of neural model")
    args = parser.parse_args()

    print("Loading datasets and training assistant...")
    bundle = load_all_datasets(seed=RANDOM_SEED)
    bilingual_train = bundle.bilingual_train
    bilingual_val = bundle.bilingual_val
    weights = np.where(
        bilingual_train["source"] == "amharic_banking_300",
        DEFAULT_MODEL_CONFIG.amharic_sample_weight,
        1.0,
    )

    if args.baseline:
        router = BaselineIntentRouter(seed=RANDOM_SEED).fit(
            bilingual_train["text"].tolist(),
            bilingual_train["intent"].tolist(),
            sample_weight=weights,
        )
        retriever = BaselineFAQRetriever(bundle.faq_kb)
    else:
        embedder = MultilingualEmbedder(DEFAULT_MODEL_CONFIG.embedding_model_name)
        router = NeuralBilingualIntentRouter(embedder=embedder, seed=RANDOM_SEED).fit(
            bilingual_train["text"].tolist(),
            bilingual_train["intent"].tolist(),
            sample_weight=weights,
            val_texts=bilingual_val["text"].tolist(),
            val_labels=bilingual_val["intent"].tolist(),
        )
        retriever = HybridFAQRetriever(bundle.faq_kb, embedder=embedder)

    assistant = BilingualBankingAssistant(
        intent_router=router,
        faq_retriever=retriever,
        guardrail_engine=FiveLayerGuardrailEngine(bundle.intent_policy, DEFAULT_GUARDRAIL_CONFIG),
        intent_policy=bundle.intent_policy,
    )

    print("\nBilingual Banking Assistant ready! Type in Amharic, English, or Amharlish ('quit' to exit).\n")
    while True:
        try:
            q = input("Customer > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"quit", "exit"}:
            break
        resp = assistant.handle_message(q)
        print(
            f"\n[{resp.action.upper()} | {resp.reason_code} | lang={resp.detected_language} | "
            f"intent={resp.predicted_intent} ({resp.intent_confidence:.1%}) | {resp.latency_ms:.1f}ms]"
        )
        print(resp.response_text)
        print("-" * 70)


if __name__ == "__main__":
    main()

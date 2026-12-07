"""Honest simple baseline: Bilingual Word+Char TF-IDF + Logistic Regression & Lexical FAQ Retrieval.

Why this is a strong, honest baseline for Project 9:
- Character n-grams (char_wb 2-5) naturally handle Amharic morphology and Ethiopic script
  without requiring an external tokenizer, while word n-grams capture English banking phrases.
- Logistic Regression produces fast, interpretable probability estimates over all 77 intents.
- TF-IDF cosine retrieval serves as a transparent lexical FAQ baseline.
- Comparing our multilingual neural Transformer against this well-tuned baseline directly
  tests whether dense cross-lingual representations actually beat lexical methods—especially
  for zero-shot Amharic transfer and code-switched phrasing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from src.config import DEFAULT_MODEL_CONFIG, ModelConfig, RANDOM_SEED
from src.language_utils import normalize_for_matching


@dataclass
class IntentPrediction:
    """Structured intent prediction output shared by baseline and neural routers."""

    intent: str
    confidence: float
    margin: float
    top_k: List[Tuple[str, float]]
    entropy: float


@dataclass
class RetrievedFAQ:
    """Structured FAQ retrieval hit with score and source citation."""

    faq_id: str
    intent: str
    score: float
    question_en: str
    question_am: str
    answer_en: str
    answer_am: str
    risk_tier: str
    policy_note: str


class BaselineIntentRouter:
    """Word + Character-ngram TF-IDF + L2-regularized Logistic Regression intent classifier."""

    def __init__(self, config: ModelConfig = DEFAULT_MODEL_CONFIG, seed: int = RANDOM_SEED):
        self.config = config
        self.seed = seed
        self.word_vec = TfidfVectorizer(
            ngram_range=config.tfidf_word_ngram_range,
            max_features=config.tfidf_max_features // 2,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=config.tfidf_char_ngram_range,
            max_features=config.tfidf_max_features,
            sublinear_tf=True,
        )
        self.clf = LogisticRegression(
            C=4.0,
            max_iter=1000,
            random_state=seed,
            class_weight="balanced",
        )
        self.classes_: np.ndarray | None = None

    def _transform(self, texts: List[str]):
        norm_texts = [normalize_for_matching(t) for t in texts]
        x_word = self.word_vec.transform(norm_texts)
        x_char = self.char_vec.transform(norm_texts)
        return hstack([x_word, x_char]).tocsr()

    def fit(
        self,
        texts: List[str],
        labels: List[str],
        sample_weight: np.ndarray | None = None,
    ) -> "BaselineIntentRouter":
        norm_texts = [normalize_for_matching(t) for t in texts]
        x_word = self.word_vec.fit_transform(norm_texts)
        x_char = self.char_vec.fit_transform(norm_texts)
        x_all = hstack([x_word, x_char]).tocsr()
        self.clf.fit(x_all, labels, sample_weight=sample_weight)
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        x_all = self._transform(texts)
        return self.clf.predict_proba(x_all)

    def predict_one(self, text: str, top_k: int = 3) -> IntentPrediction:
        probs = self.predict_proba([text])[0]
        return build_intent_prediction(probs, self.classes_, top_k=top_k)

    def predict_batch(self, texts: List[str], top_k: int = 3) -> List[IntentPrediction]:
        probs_mat = self.predict_proba(texts)
        return [build_intent_prediction(p, self.classes_, top_k=top_k) for p in probs_mat]


class BaselineFAQRetriever:
    """Lexical TF-IDF (word + char_wb) cosine similarity retriever over bilingual FAQs."""

    def __init__(self, faq_kb: List[Dict[str, Any]]):
        self.faq_kb = faq_kb
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True
        )
        corpus = [self._faq_to_doc(item) for item in faq_kb]
        x_w = self.word_vec.fit_transform(corpus)
        x_c = self.char_vec.fit_transform(corpus)
        self.doc_matrix = hstack([x_w, x_c]).tocsr()

    @staticmethod
    def _faq_to_doc(item: Dict[str, Any]) -> str:
        raw = " ".join(
            [
                item["intent"].replace("_", " "),
                item["question_en"],
                item["question_am"],
                item["answer_en"],
                item["answer_am"],
            ]
        )
        return normalize_for_matching(raw)

    def retrieve(self, query: str, top_k: int = 3, intent_hint: str | None = None) -> List[RetrievedFAQ]:
        q_norm = normalize_for_matching(query)
        q_vec = hstack([self.word_vec.transform([q_norm]), self.char_vec.transform([q_norm])])
        scores = cosine_similarity(q_vec, self.doc_matrix)[0]

        order = np.argsort(scores)[::-1][:top_k]
        hits: List[RetrievedFAQ] = []
        for idx in order:
            item = self.faq_kb[int(idx)]
            hits.append(
                RetrievedFAQ(
                    faq_id=item["faq_id"],
                    intent=item["intent"],
                    score=float(scores[int(idx)]),
                    question_en=item["question_en"],
                    question_am=item["question_am"],
                    answer_en=item["answer_en"],
                    answer_am=item["answer_am"],
                    risk_tier=item["risk_tier"],
                    policy_note=item["policy_note"],
                )
            )
        return hits


def build_intent_prediction(
    probs: np.ndarray, classes: np.ndarray, top_k: int = 3
) -> IntentPrediction:
    """Convert a calibrated or raw probability vector into an IntentPrediction."""
    order = np.argsort(probs)[::-1]
    top1_idx = int(order[0])
    top2_idx = int(order[1]) if len(order) > 1 else top1_idx

    top1_prob = float(probs[top1_idx])
    top2_prob = float(probs[top2_idx]) if len(order) > 1 else 0.0
    margin = top1_prob - top2_prob

    # Normalized Shannon entropy in [0, 1]
    clipped = np.clip(probs, 1e-12, 1.0)
    entropy = float(-np.sum(clipped * np.log(clipped)) / np.log(len(probs)))

    top_pairs = [(str(classes[int(i)]), float(probs[int(i)])) for i in order[:top_k]]
    return IntentPrediction(
        intent=str(classes[top1_idx]),
        confidence=top1_prob,
        margin=margin,
        top_k=top_pairs,
        entropy=entropy,
    )

"""State-of-the-art Bilingual Neural Intent Router & Hybrid Dense+Lexical FAQ Retriever.

Architecture:
1. Shared Cross-Lingual Transformer Encoder (`paraphrase-multilingual-MiniLM-L12-v2` or
   `intfloat/multilingual-e5-small`), which projects both Ethiopic-script Amharic and
   English banking utterances into a shared L2-normalized semantic embedding space.
2. Feature-enriched Bilingual Intent Classifier: concatenates dense multilingual
   Transformer embeddings with SVD-projected character/word n-grams (to preserve exact
   code-switched / Romanized Amharic stems like "teftobignal", "aldersm", "watew")
   followed by L2-regularized multinomial logistic regression + post-hoc Temperature
   Scaling calibrated on the held-out validation set (minimizing NLL / ECE).
3. Hybrid Dense + Lexical (Reciprocal Rank Fusion) FAQ Retriever with intent-aware
   re-ranking and grounding similarity check.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from src.baseline_model import IntentPrediction, RetrievedFAQ, build_intent_prediction
from src.config import DEFAULT_MODEL_CONFIG, ModelConfig, RANDOM_SEED
from src.language_utils import normalize_for_matching


class MultilingualEmbedder:
    """Wrapper around SentenceTransformers with graceful caching and batch encoding."""

    def __init__(self, model_name: str = DEFAULT_MODEL_CONFIG.embedding_model_name):
        self.model_name = model_name
        self._model = None
        self._is_e5 = "e5" in model_name.lower()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name)

    def encode(
        self,
        texts: List[str],
        is_query: bool = True,
        batch_size: int = 64,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self._ensure_loaded()
        if self._is_e5:
            prefix = "query: " if is_query else "passage: "
            prepared = [prefix + t.strip() for t in texts]
        else:
            prepared = [t.strip() for t in texts]
        embeddings = self._model.encode(
            prepared,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )
        return np.asarray(embeddings, dtype=np.float32)


class NeuralBilingualIntentRouter:
    """Multilingual Transformer + Hybrid Lexical SVD + Temperature-Calibrated Classifier."""

    def __init__(
        self,
        embedder: MultilingualEmbedder | None = None,
        config: ModelConfig = DEFAULT_MODEL_CONFIG,
        use_lexical_fusion: bool = True,
        seed: int = RANDOM_SEED,
    ):
        self.config = config
        self.seed = seed
        self.embedder = embedder or MultilingualEmbedder(config.embedding_model_name)
        self.use_lexical_fusion = use_lexical_fusion

        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            max_features=25000,
            sublinear_tf=True,
        )
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=15000,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.svd = TruncatedSVD(n_components=128, random_state=seed)
        self.clf = LogisticRegression(
            C=config.classifier_c,
            max_iter=1500,
            random_state=seed,
            class_weight="balanced",
        )
        self.temperature: float = 1.0
        self.classes_: np.ndarray | None = None

    def _encode_features(
        self,
        texts: List[str],
        precomputed_embeddings: np.ndarray | None = None,
        fit_lexical: bool = False,
    ) -> np.ndarray:
        dense = (
            precomputed_embeddings
            if precomputed_embeddings is not None
            else self.embedder.encode(texts, is_query=True)
        )
        if not self.use_lexical_fusion:
            return dense

        norm_texts = [normalize_for_matching(t) for t in texts]
        if fit_lexical:
            x_lex = hstack(
                [self.word_vec.fit_transform(norm_texts), self.char_vec.fit_transform(norm_texts)]
            ).tocsr()
            n_comp = min(128, max(2, min(x_lex.shape) - 1))
            if self.svd.n_components != n_comp:
                self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
            lex_dense = self.svd.fit_transform(x_lex).astype(np.float32)
        else:
            x_lex = hstack(
                [self.word_vec.transform(norm_texts), self.char_vec.transform(norm_texts)]
            ).tocsr()
            lex_dense = self.svd.transform(x_lex).astype(np.float32)

        # Normalize lexical branch so dense Transformer features remain well-scaled
        norms = np.linalg.norm(lex_dense, axis=1, keepdims=True)
        lex_dense = lex_dense / np.clip(norms, 1e-8, None)
        return np.hstack([dense, 0.55 * lex_dense])

    def fit(
        self,
        texts: List[str],
        labels: List[str],
        sample_weight: np.ndarray | None = None,
        val_texts: List[str] | None = None,
        val_labels: List[str] | None = None,
        precomputed_train_emb: np.ndarray | None = None,
        precomputed_val_emb: np.ndarray | None = None,
    ) -> "NeuralBilingualIntentRouter":
        x_train = self._encode_features(
            texts, precomputed_embeddings=precomputed_train_emb, fit_lexical=True
        )
        self.clf.fit(x_train, labels, sample_weight=sample_weight)
        self.classes_ = self.clf.classes_

        if val_texts is not None and val_labels is not None and len(val_texts) > 0:
            self.calibrate_temperature(
                val_texts, val_labels, precomputed_val_emb=precomputed_val_emb
            )
        return self

    def calibrate_temperature(
        self,
        val_texts: List[str],
        val_labels: List[str],
        precomputed_val_emb: np.ndarray | None = None,
    ) -> float:
        """Fit post-hoc temperature scaling scalar T > 0 on validation set NLL."""
        x_val = self._encode_features(
            val_texts, precomputed_embeddings=precomputed_val_emb, fit_lexical=False
        )
        logits = self.clf.decision_function(x_val)
        class_to_idx = {str(c): i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[str(lbl)] for lbl in val_labels if str(lbl) in class_to_idx])
        valid_mask = np.array([str(lbl) in class_to_idx for lbl in val_labels])
        logits = logits[valid_mask]

        def nll_loss(temp: float) -> float:
            scaled_probs = softmax(logits / temp, axis=1)
            true_probs = np.clip(scaled_probs[np.arange(len(y_idx)), y_idx], 1e-12, 1.0)
            return float(-np.mean(np.log(true_probs)))

        res = minimize_scalar(nll_loss, bounds=(0.2, 5.0), method="bounded")
        self.temperature = float(res.x)
        return self.temperature

    def predict_proba(
        self,
        texts: List[str],
        precomputed_emb: np.ndarray | None = None,
    ) -> np.ndarray:
        x = self._encode_features(texts, precomputed_embeddings=precomputed_emb, fit_lexical=False)
        logits = self.clf.decision_function(x)
        return softmax(logits / self.temperature, axis=1)

    def predict_one(self, text: str, top_k: int = 3) -> IntentPrediction:
        probs = self.predict_proba([text])[0]
        return build_intent_prediction(probs, self.classes_, top_k=top_k)

    def predict_batch(
        self,
        texts: List[str],
        top_k: int = 3,
        precomputed_emb: np.ndarray | None = None,
    ) -> List[IntentPrediction]:
        probs_mat = self.predict_proba(texts, precomputed_emb=precomputed_emb)
        return [build_intent_prediction(p, self.classes_, top_k=top_k) for p in probs_mat]


class HybridFAQRetriever:
    """Hybrid Dense Multilingual Embedding + Lexical TF-IDF FAQ Retriever with RRF & Intent Boost."""

    def __init__(
        self,
        faq_kb: List[Dict[str, Any]],
        embedder: MultilingualEmbedder,
        config: ModelConfig = DEFAULT_MODEL_CONFIG,
    ):
        self.faq_kb = faq_kb
        self.embedder = embedder
        self.config = config

        # Build dense index over both English and Amharic FAQ questions+answers
        dense_docs_en = [f"{item['question_en']} {item['answer_en']}" for item in faq_kb]
        dense_docs_am = [f"{item['question_am']} {item['answer_am']}" for item in faq_kb]
        self.emb_en = embedder.encode(dense_docs_en, is_query=False)
        self.emb_am = embedder.encode(dense_docs_am, is_query=False)

        # Build lexical index for exact code-switched/numeric/keyword matching
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True
        )
        lex_docs = [
            normalize_for_matching(
                f"{item['intent'].replace('_', ' ')} {item['question_en']} {item['question_am']} "
                f"{item['answer_en']} {item['answer_am']}"
            )
            for item in faq_kb
        ]
        self.lex_matrix = hstack(
            [self.word_vec.fit_transform(lex_docs), self.char_vec.fit_transform(lex_docs)]
        ).tocsr()

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        intent_hint: str | None = None,
        intent_confidence: float = 0.0,
        query_emb: np.ndarray | None = None,
    ) -> List[RetrievedFAQ]:
        q_emb = (
            query_emb.reshape(1, -1)
            if query_emb is not None
            else self.embedder.encode([query], is_query=True)
        )
        dense_sim_en = (q_emb @ self.emb_en.T)[0]
        dense_sim_am = (q_emb @ self.emb_am.T)[0]
        dense_scores = np.maximum(dense_sim_en, dense_sim_am)

        q_norm = normalize_for_matching(query)
        q_lex = hstack([self.word_vec.transform([q_norm]), self.char_vec.transform([q_norm])])
        lex_scores = cosine_similarity(q_lex, self.lex_matrix)[0]

        # Reciprocal Rank Fusion blended with raw dense similarity for calibrated gating
        dense_ranks = np.argsort(np.argsort(-dense_scores)) + 1
        lex_ranks = np.argsort(np.argsort(-lex_scores)) + 1
        rrf_raw = (
            self.config.dense_weight / (self.config.rrf_k + dense_ranks)
            + self.config.lexical_weight / (self.config.rrf_k + lex_ranks)
        )
        rrf_norm = rrf_raw / max(float(np.max(rrf_raw)), 1e-8)

        combined = 0.60 * dense_scores + 0.25 * lex_scores + 0.15 * rrf_norm

        # Intent-aware grounding boost when intent router is confident
        if intent_hint is not None and intent_confidence >= 0.45:
            for idx, item in enumerate(self.faq_kb):
                if item["intent"] == intent_hint:
                    combined[idx] += 0.25 * intent_confidence

        order = np.argsort(combined)[::-1][:top_k]
        hits: List[RetrievedFAQ] = []
        for idx in order:
            item = self.faq_kb[int(idx)]
            hits.append(
                RetrievedFAQ(
                    faq_id=item["faq_id"],
                    intent=item["intent"],
                    score=float(np.clip(combined[int(idx)], 0.0, 1.0)),
                    question_en=item["question_en"],
                    question_am=item["question_am"],
                    answer_en=item["answer_en"],
                    answer_am=item["answer_am"],
                    risk_tier=item["risk_tier"],
                    policy_note=item["policy_note"],
                )
            )
        return hits

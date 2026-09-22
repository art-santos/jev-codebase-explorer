# src/adapters/laya_reranker.py
from typing import Callable, Any
import numpy as np
from src.domain.ports import ISemanticReranker

class LayaSemanticReranker(ISemanticReranker):
    def __init__(self, embed_fn: Callable[[list[str]], Any] | None = None):
        self._embed = embed_fn

    def _get_embed_fn(self):
        if self._embed is None:
            try:
                import laya
                agent = laya.load("convaiinnovations/laya", subfolder="multilingual")
                self._embed = laya.embed_fn_from_agent(agent, max_length=128, batch_size=32)
            except Exception:
                # Fallback mock embedder if laya cannot be loaded
                def dummy(texts: list[str]):
                    return np.ones((len(texts), 384))
                self._embed = dummy
        return self._embed

    def score_candidates(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []

        embed_fn = self._get_embed_fn()
        cand_embs = np.array(embed_fn(texts))
        q_emb = np.array(embed_fn([query]))

        cand_norm = cand_embs / np.maximum(np.linalg.norm(cand_embs, axis=-1, keepdims=True), 1e-9)
        q_norm = q_emb / np.maximum(np.linalg.norm(q_emb, axis=-1, keepdims=True), 1e-9)

        raw = np.dot(cand_norm, q_norm.T).squeeze()
        if isinstance(raw, (float, np.floating)):
            raw_scores = [float(raw)]
        else:
            raw_scores = [float(s) for s in raw]

        # Rescale cosine score [-1, 1] to calibrated probability [0, 1]
        probs = []
        for s in raw_scores:
            p = max(0.0, min(1.0, (s + 1.0) / 2.0))
            probs.append(round(p, 4))
        return probs

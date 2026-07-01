from dataclasses import dataclass, field
from typing import Callable
import hashlib

@dataclass
class Probe:
    query: str
    qtype: str
    retrievers_used: list[str]
    iterations: int
    cache_hit: bool = False
    fused_top_k: list[str] = field(default_factory=list)

class ThinkingAwareOrchestrator:
    def __init__(self, llm, vector_store, bm25_store, graph_store=None,
                 hyde_cache: dict | None = None, max_iters: int = 2):
        self.llm = llm
        self.vector = vector_store
        self.bm25 = bm25_store
        self.graph = graph_store
        self.hyde_cache = hyde_cache or {}
        self.max_iters = max_iters

    def _classify(self, query: str) -> str:
        # Prompt compacto al LLM; devuelve una etiqueta cerrada.
        ...

    def _hyde(self, query: str) -> str:
        key = hashlib.sha256(query.encode()).hexdigest()[:16]
        if key in self.hyde_cache:
            return self.hyde_cache[key]
        hyp = self.llm.complete(
            f"Responde de forma grounded y concisa: {query}"
        ).text
        self.hyde_cache[key] = hyp
        return hyp

    def _retrieve_one(self, query: str, qtype: str) -> list[tuple[str, float]]:
        retrievers, alpha = self._select_retrievers(qtype)
        per_source = []
        for r in retrievers:
            per_source.append(r.search(query, top_k=20))
        return reciprocal_rank_fusion(per_source, alpha=alpha)

    def answer(self, query: str) -> tuple[str, Probe]:
        qtype = self._classify(query)
        all_chunks = []
        for i in range(self.max_iters):
            batch = self._retrieve_one(query, qtype)
            all_chunks.extend(batch)
            if self._is_sufficient(batch):
                break
        ranked = self._rerank(all_chunks)[:8]
        answer = self.llm.complete(
            f"Responde grounding en:\n{ranked}\n\nPregunta: {query}"
        ).text
        probe = Probe(
            query=query, qtype=qtype,
            retrievers_used=self._last_retrievers,
            iterations=i + 1,
            fused_top_k=[c[0] for c in ranked],
        )
        return answer, probe
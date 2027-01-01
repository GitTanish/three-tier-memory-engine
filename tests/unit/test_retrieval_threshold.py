"""Dense abstention floor: candidates at/below embedder.min_cosine are excluded."""

from uuid import UUID, uuid4

from memory_engine.models import MemoryRecord, MemoryTier
from memory_engine.retrieval import rank_memories


class StubEmbedder:
    id = "stub"
    dimension = 2
    min_cosine = 0.5

    def embed(self, text: str) -> list[float]:
        return {
            "query": [1.0, 0.0],
            "low": [0.05, 1.0],    # cosine ~0.05 with query
            "high": [0.9, 0.1],    # cosine ~0.99 with query
        }[text]


def test_dense_floor_excludes_low_cosine_candidates() -> None:
    owner = uuid4()
    low = MemoryRecord(tier=MemoryTier.SEMANTIC, content="low", owner_agent_id=owner)
    high = MemoryRecord(tier=MemoryTier.SEMANTIC, content="high", owner_agent_id=owner)
    emb = StubEmbedder()
    embeddings = {low.id: emb.embed("low"), high.id: emb.embed("high")}

    hits = rank_memories(query="query", memories=[low, high],
                         embeddings=embeddings, embedder=emb)

    assert [h.memory.id for h in hits] == [high.id]
    assert hits[0].dense_rank == 1
    assert hits[0].lexical_rank is None

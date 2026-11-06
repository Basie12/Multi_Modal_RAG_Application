from qdrant_client import QdrantClient
from src.ingestion import IngestionPipeline
from src.repositories.qdrant_repo import QdrantRepository
from src.retrieval import RetrievalService
from src.generation import GenerationService
from src.core.context import single_tenant, system_context

repo = QdrantRepository(client=QdrantClient(path="./data/qdrant"))
ing = IngestionPipeline(repository=repo)
print(ing.ingest("data/NASA_SpaceX_COTS_Space_Act_Agreement.pdf",
                 ctx=single_tenant("contracts", "v1")).summary())

gen = GenerationService(retrieval=RetrievalService(repository=repo, embedder=ing.embedder))
ctx = system_context()

for q in ["How much is NASA paying SpaceX for the first milestone?",
          "What happens to NASA's liability if it terminates the agreement unilaterally?",
          "What is the late-delivery penalty rate?"]:  # last one is not in the document: should abstain
    a = gen.answer(q, ctx)
    print()
    print("Q:", q)
    print(a.rendered())
    print("  ", a.summary())

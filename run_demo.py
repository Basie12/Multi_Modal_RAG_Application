from qdrant_client import QdrantClient
from src.ingestion import IngestionPipeline
from src.repositories.qdrant_repo import QdrantRepository
from src.retrieval import RetrievalService
from src.generation import GenerationService
from src.core.context import single_tenant, system_context

repo = QdrantRepository(client=QdrantClient(path="./data/qdrant"))
ing = IngestionPipeline(repository=repo)
print(ing.ingest("data/Client_Contracts_Policies_and_Incident_Records.pdf",
                 ctx=single_tenant("contracts", "v1")).summary())

gen = GenerationService(retrieval=RetrievalService(repository=repo, embedder=ing.embedder))
ctx = system_context()

for q in ["What is the notice period for termination?",
          "What is the limitation of liability?"]:
    a = gen.answer(q, ctx)
    print()
    print("Q:", q)
    print(a.rendered())
    print("  ", a.summary())

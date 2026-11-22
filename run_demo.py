from qdrant_client import QdrantClient
from src.ingestion import IngestionPipeline
from src.repositories.qdrant_repo import QdrantRepository
from src.retrieval import RetrievalService
from src.generation import GenerationService
from src.core.context import system_context

repo = QdrantRepository(client=QdrantClient(path="./data/qdrant"))
ing = IngestionPipeline(repository=repo)
# Both demo contracts; document_id = file name, which the golden set expects.
for result in ing.ingest_directory("data"):
    print(result.summary())

gen = GenerationService(retrieval=RetrievalService(repository=repo, embedder=ing.embedder))
ctx = system_context()

for q in ["How much is NASA paying SpaceX for the first COTS milestone?",
          "When is the Starship orbital flight attempt scheduled under CCSC2?",   # answered from the milestone table
          "What is the late-delivery penalty rate?"]:  # in neither document: should abstain
    a = gen.answer(q, ctx)
    print()
    print("Q:", q)
    print(a.rendered())
    print("  ", a.summary())

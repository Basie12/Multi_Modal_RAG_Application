from qdrant_client import QdrantClient

from config.settings import settings
from src.core.context import system_context
from src.generation import GenerationService
from src.ingestion import IngestionPipeline
from src.repositories.qdrant_repo import QdrantRepository
from src.retrieval import RetrievalService

repo = QdrantRepository(client=QdrantClient(path="./data/qdrant"))
ing = IngestionPipeline(repository=repo)
# The three labels; document_id = file name (keytruda, eliquis, xarelto), which the golden set expects.
for result in ing.ingest_directory(settings.data_dir):
    print(result.summary())

gen = GenerationService(retrieval=RetrievalService(repository=repo, embedder=ing.embedder))
ctx = system_context()

for q in ["What is the recommended ELIQUIS dose for nonvalvular atrial fibrillation, and when is it reduced?",
          "In ARISTOTLE, what was the major bleeding hazard ratio for ELIQUIS versus warfarin?",   # answered from a table
          "What is the price of a 30-day supply of XARELTO?"]:  # in no label: should abstain
    a = gen.answer(q, ctx)
    print()
    print("Q:", q)
    print(a.rendered())
    print("  ", a.summary())

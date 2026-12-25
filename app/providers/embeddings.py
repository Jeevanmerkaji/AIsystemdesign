from langchain_huggingface import HuggingFaceEmbeddings

from app.config import Settings


def get_embeddings(settings: Settings) -> HuggingFaceEmbeddings:
    """The embedding model used everywhere in DocuMind (text → vector).

    Runs on this machine: no API key. The model is downloaded on first use.
    """
    return HuggingFaceEmbeddings(model_name=settings.embedding_model)

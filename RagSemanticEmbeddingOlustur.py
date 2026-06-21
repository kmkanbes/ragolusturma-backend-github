"""Metin listesini Semantic RAG ile böler.

ingest4_documentid.py'deki SemanticChunker yaklaşımının birebir aynısı:
cümleler arası anlam kaymasını algılayıp metni öyle parçalar.
Embedding işleminin kendisi kaydetme aşamasında (Chroma) yapılır;
bu modül yalnızca anlamsal parçaları üretir.
"""
from langchain_experimental.text_splitter import SemanticChunker


def embedding_parcalari_olustur(documents: list, embeddings) -> list:
    """Document listesini anlamsal parçalara böler ve parça listesini döner.

    embeddings: SemanticChunker'ın anlam kaymasını ölçmek için kullandığı model
    (config.embedding_yukle() ile elde edilen bge-m3).
    """
    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",
    )
    return splitter.split_documents(documents)

"""PDF kaynak belgeden metin (Document) listesi oluşturur.

ingest4_documentid.py ile aynı yükleyiciyi (PyMuPDFLoader) kullanır.
"""
from langchain_community.document_loaders import PyMuPDFLoader


def pdf_den_metin(dosya_yolu: str) -> list:
    """Verilen PDF dosyasını okuyup langchain Document listesi döner."""
    loader = PyMuPDFLoader(dosya_yolu)
    return loader.load()

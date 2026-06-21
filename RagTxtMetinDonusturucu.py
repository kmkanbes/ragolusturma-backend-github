"""TXT kaynak belgeden metin (Document) listesi oluşturur."""
from langchain_community.document_loaders import TextLoader


def txt_den_metin(dosya_yolu: str) -> list:
    """Verilen TXT dosyasını okuyup langchain Document listesi döner."""
    loader = TextLoader(dosya_yolu, encoding="utf-8", autodetect_encoding=True)
    return loader.load()

"""RAG oluşturma orkestratörü.

ingest4_documentid.py'nin parçalara ayrılmış modüllerini sırayla çağırır:
  kaynak belge -> metin listesi -> (semantic | semantic_with_llm) parçalama -> Chroma'ya kaydet

REST API (rag_api.py) ve MCP sunucusu (ragOlustur_mcp_server.py) bu modülü kullanır.
"""
import os

import config
from RagPdfMetinDonusturucu import pdf_den_metin
from RagTxtMetinDonusturucu import txt_den_metin
from RagSemanticEmbeddingOlustur import embedding_parcalari_olustur
from RagSemanticEmbeddingOlusturWithllm import embedding_parcalari_olustur_llm
from RagSemanticEmbeddingKaydetChroma import kaydet, kayitli_dokumanlar


def _metin_listesi(dosya_yolu: str) -> list:
    """Dosya türüne göre uygun dönüştürücüyü seçip metin listesi üretir."""
    uzanti = os.path.splitext(dosya_yolu)[1].lower()
    if uzanti == ".pdf":
        return pdf_den_metin(dosya_yolu)
    if uzanti == ".txt":
        return txt_den_metin(dosya_yolu)
    raise ValueError(f"Desteklenmeyen dosya türü: {uzanti}")


def rag_olustur(dosya_yollari: list, yontem: str = config.YONTEM_SEMANTIC,
                model: str | None = None,
                cihaz: str = config.VARSAYILAN_CIHAZ) -> list:
    """Verilen dosyaları RAG'lar ve her dosya için sonuç (başarılı/başarısız) döner.

    dosya_yollari: işlenecek dosyaların tam yolları
    yontem: "semantic" veya "semantic_with_llm"
    model: yontem "semantic_with_llm" ise kullanılacak LM Studio modeli
    cihaz: embedding hesabının yapılacağı cihaz ("cpu" veya "cuda")
    """
    embeddings = config.embedding_yukle(cihaz)
    sonuclar: list = []

    for yol in dosya_yollari:
        ad = os.path.basename(yol)
        document_id = os.path.splitext(ad)[0]
        try:
            documents = _metin_listesi(yol)

            if yontem == config.YONTEM_SEMANTIC_LLM:
                chunks = embedding_parcalari_olustur_llm(documents, model)
            else:
                chunks = embedding_parcalari_olustur(documents, embeddings)

            adet = kaydet(chunks, document_id, ad, embeddings)
            sonuclar.append({
                "dosya": ad,
                "document_id": document_id,
                "basarili": True,
                "parca_sayisi": adet,
                "hata": None,
            })
            print(f"[ragOlustur] BAŞARILI: {ad} -> {adet} parça")
        except Exception as e:
            sonuclar.append({
                "dosya": ad,
                "document_id": document_id,
                "basarili": False,
                "parca_sayisi": 0,
                "hata": str(e),
            })
            print(f"[ragOlustur] BAŞARISIZ: {ad} -> {e}")

    return sonuclar


def listele() -> list:
    """Daha önce embedding yapılmış dokümanların özetini döner.

    Listeleme embedding HESABI gerektirmez; bu yüzden zaten yüklü olan
    embedding nesnesini tekrar kullanır (gereksiz ikinci model yüklemez).
    """
    embeddings = config.mevcut_embedding()
    return kayitli_dokumanlar(embeddings)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Kullanım: python ragOlustur.py <dosya1> [dosya2 ...] [--llm <model>] [--gpu]")
        sys.exit(1)

    args = sys.argv[1:]

    secili_cihaz = config.CIHAZ_CPU
    if "--gpu" in args:
        secili_cihaz = config.CIHAZ_GPU
        args = [a for a in args if a != "--gpu"]

    secili_model = None
    secili_yontem = config.YONTEM_SEMANTIC
    if "--llm" in args:
        idx = args.index("--llm")
        secili_yontem = config.YONTEM_SEMANTIC_LLM
        secili_model = args[idx + 1] if idx + 1 < len(args) else None
        args = args[:idx]

    print(rag_olustur(args, yontem=secili_yontem, model=secili_model, cihaz=secili_cihaz))

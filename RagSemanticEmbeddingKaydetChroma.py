"""Anlamsal parçaları Chroma'ya embedding'leyerek kaydeder.

Kaynak sisteme (vektör deposu) göre değişebilen kaydetme katmanı.
Bu dosya Chroma implementasyonudur; ileride RagSemanticEmbeddingKaydetSQlite.py
gibi başka kaynaklar için kardeş dosyalar eklenebilir.

ingest4_documentid.py standardı:
- document_id = dosya adı (uzantısız)
- version_date = ingestion zamanı

Güvenli yeniden yazma sırası (veri kaybı olmasın diye):
1. Yeni parçalara benzersiz bir batch_id verilir ve ÖNCE eklenir.
2. Ekleme başarılı olursa, aynı document_id'nin ESKİ (farklı batch_id'li) kayıtları silinir.
Böylece embedding/ekleme aşamasında hata olsa bile eski kayıt el değmeden kalır.
"""
import uuid
from datetime import datetime

from langchain_chroma import Chroma

import config


def _vector_db(embeddings) -> Chroma:
    return Chroma(
        persist_directory=config.DB_YOLU,
        collection_name=config.KOLEKSIYON_ADI,
        embedding_function=embeddings,
    )


def kaydet(chunks: list, document_id: str, source_file: str, embeddings) -> int:
    """Verilen parçaları Chroma'ya kaydeder ve kaydedilen parça sayısını döner.

    Sıra: önce yeniyi ekle, sonra eski sürümü sil. Ekleme başarısız olursa
    eski kayıt korunur (delete'e hiç gelinmez).
    """
    db = _vector_db(embeddings)
    version_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    batch_id = uuid.uuid4().hex  # bu RAG çalışmasını benzersiz tanımlar

    # İlk RAG ise eklenecek parça yok demektir; yine de eski kayıt varsa temizle.
    if not chunks:
        try:
            db.delete(where={"document_id": document_id})
        except Exception as e:
            print(f"[kaydet] Eski kayıt silme uyarısı (atlanabilir): {e}")
        return 0

    # Metadata ekle (yeni sürümün batch_id'si dahil)
    for i, chunk in enumerate(chunks):
        chunk.metadata["document_id"] = document_id
        chunk.metadata["source_file"] = source_file
        chunk.metadata["chunk_index"] = i
        chunk.metadata["version_date"] = version_date
        chunk.metadata["batch_id"] = batch_id

    # 1. Önce yeniyi ekle. Burada hata olursa eski kayıt el değmemiş kalır.
    db.add_documents(chunks)

    # 2. Ekleme başarılı: aynı document_id'nin ESKİ kayıtlarını sil.
    #    Silmeyi Python tarafında id bazlı yaparız; böylece batch_id alanı OLMAYAN
    #    (önceki sürümlerde kaydedilmiş) eski kayıtlar da güvenle temizlenir.
    try:
        mevcut = db.get(where={"document_id": document_id}, include=["metadatas"])
        silinecek_ids = [
            _id
            for _id, md in zip(mevcut.get("ids", []), mevcut.get("metadatas", []))
            if (md or {}).get("batch_id") != batch_id
        ]
        if silinecek_ids:
            db.delete(ids=silinecek_ids)
    except Exception as e:
        print(f"[kaydet] Eski sürüm silme uyarısı (atlanabilir): {e}")

    return len(chunks)


def kayitli_dokumanlar(embeddings) -> list:
    """Daha önce embedding yapılmış dokümanları (document_id bazında) özetler.

    Listele sayfası için: her doküman için parça sayısı ve son sürüm tarihi.
    """
    db = _vector_db(embeddings)
    veri = db.get(include=["metadatas"])
    metadatas = veri.get("metadatas") or []

    ozet: dict = {}
    for md in metadatas:
        if not md:
            continue
        doc_id = md.get("document_id", "(bilinmiyor)")
        kayit = ozet.setdefault(
            doc_id,
            {
                "document_id": doc_id,
                "source_file": md.get("source_file", ""),
                "parca_sayisi": 0,
                "version_date": md.get("version_date", ""),
            },
        )
        kayit["parca_sayisi"] += 1
        # En güncel version_date'i sakla
        if md.get("version_date", "") > kayit["version_date"]:
            kayit["version_date"] = md.get("version_date", "")
            kayit["source_file"] = md.get("source_file", kayit["source_file"])

    return sorted(ozet.values(), key=lambda x: x["version_date"], reverse=True)

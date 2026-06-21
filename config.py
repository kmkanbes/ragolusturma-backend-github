"""Merkezi yapılandırma ve paylaşılan kaynaklar.

ingest4_documentid.py standardını temel alır:
- Embedding: BAAI/bge-m3
- Vektör deposu: Chroma -> D:\\chroma_data\\rag, koleksiyon: pdf_arsivim_v2
"""
import os

# ==========================================================
# CPU THREAD LİMİTİ (ingest4 standardı)
# torch import'undan ÖNCE ayarlanmalı, bu yüzden burada.
# ==========================================================
MAX_THREADS = 8
os.environ.setdefault("OMP_NUM_THREADS", str(MAX_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(MAX_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(MAX_THREADS))
os.environ.setdefault("NUMEXPR_NUM_THREADS", str(MAX_THREADS))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ==========================================================
# CHROMA (eski projeyle birebir aynı konum)
# ==========================================================
DB_YOLU = os.environ.get("RAG_DB_YOLU", r"D:\chroma_data\rag")
KOLEKSIYON_ADI = os.environ.get("RAG_KOLEKSIYON", "pdf_arsivim_v2")

# ==========================================================
# EMBEDDING MODELİ
# ==========================================================
EMBEDDING_MODEL_NAME = os.environ.get("RAG_EMBEDDING_MODEL", "BAAI/bge-m3")

# ==========================================================
# LM STUDIO (OpenAI uyumlu yerel API) - "semantic with llm" için
# ==========================================================
LM_STUDIO_BASE_URL = os.environ.get("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
LM_STUDIO_API_KEY = os.environ.get("LM_STUDIO_API_KEY", "lm-studio")  # LM Studio anahtar istemez

# ==========================================================
# RAG YÖNTEMLERİ
# ==========================================================
YONTEM_SEMANTIC = "semantic"
YONTEM_SEMANTIC_LLM = "semantic_with_llm"

# Desteklenen dosya uzantıları
DESTEKLENEN_UZANTILAR = (".pdf", ".txt")

# ==========================================================
# CİHAZ (embedding hesabı CPU'da mı GPU'da mı yapılsın)
# Kullanıcı UI'den seçer; varsayılan CPU.
# ==========================================================
CIHAZ_CPU = "cpu"
CIHAZ_GPU = "cuda"
VARSAYILAN_CIHAZ = CIHAZ_CPU


def gpu_kullanilabilir() -> bool:
    """Sistemde CUDA destekli GPU var mı? (UI'de GPU seçeneğini açmak için)"""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


# ==========================================================
# PAYLAŞILAN EMBEDDING NESNELERİ (cihaz bazında tembel yükleme)
# Model ağırdır (~2GB); her cihaz için bir kez yüklenir ve tekrar kullanılır.
# ==========================================================
_embeddings: dict = {}
_thread_ayarlandi = False


def _thread_ayarla():
    """torch thread limitlerini bir kez, güvenli şekilde uygular.

    set_num_interop_threads yalnızca paralel iş başlamadan önce ve bir kez
    ayarlanabilir; ikinci çağrıda RuntimeError fırlatır. Bu yüzden tek seferlik
    ve hataya dayanıklı tutulur.
    """
    global _thread_ayarlandi
    if _thread_ayarlandi:
        return
    _thread_ayarlandi = True
    import torch
    try:
        torch.set_num_threads(MAX_THREADS)
        torch.set_num_interop_threads(2)
    except RuntimeError:
        # Paralel iş zaten başlamışsa interop threads ayarlanamaz; sorun değil.
        pass


def embedding_yukle(cihaz: str = VARSAYILAN_CIHAZ):
    """Seçilen cihaz için bge-m3 embedding nesnesini döner.

    cihaz: "cpu" veya "cuda". İlk çağrıda yükler, sonra cihaz bazında önbellekten verir.
    """
    cihaz = CIHAZ_GPU if cihaz == CIHAZ_GPU else CIHAZ_CPU

    if cihaz not in _embeddings:
        import torch
        _thread_ayarla()
        from langchain_huggingface import HuggingFaceEmbeddings

        if cihaz == CIHAZ_GPU and not torch.cuda.is_available():
            raise RuntimeError("GPU (CUDA) bulunamadı. Lütfen CPU seçin.")

        print(f"[config] Embedding modeli yükleniyor: {EMBEDDING_MODEL_NAME} ({cihaz})")
        _embeddings[cihaz] = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": cihaz},
        )
        print(f"[config] Embedding modeli hazır ({cihaz}).")

    return _embeddings[cihaz]


def mevcut_embedding():
    """Listeleme gibi embedding HESABI gerektirmeyen işler için:
    zaten yüklü bir embedding varsa onu döner (CPU/GPU farketmez), yoksa
    varsayılan cihazda yükler. Böylece ikinci bir model gereksiz yere yüklenmez.
    """
    if _embeddings:
        # Halihazırda yüklü herhangi bir cihazdaki embedding'i tekrar kullan.
        return next(iter(_embeddings.values()))
    return embedding_yukle(VARSAYILAN_CIHAZ)

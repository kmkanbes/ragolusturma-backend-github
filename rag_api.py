"""ragOlusturma REST API.

Çalıştırma:
  python rag_api.py
  # ya da:  uvicorn rag_api:app --host 0.0.0.0 --port 8000

Uçlar (ragOlusturma-ui bunları kullanır):
  GET  /saglik          -> servis canlı mı
  GET  /cihazlar        -> CPU her zaman; GPU varsa onu da bildirir
  GET  /modeller        -> LM Studio'daki model listesi ("semantic with llm" için)
  POST /rag/olustur     -> yüklenen belgeleri RAG'lar (yöntem + opsiyonel model + cihaz)
  GET  /dokumanlar      -> daha önce embedding yapılmış dokümanlar
"""
import os
import shutil
import tempfile

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import config
import ragOlustur

app = FastAPI(title="ragOlustur API", version="1.0.0")

# Angular dev server (ng serve) ve genel erişim için CORS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/saglik")
def saglik():
    return {"durum": "ok"}


@app.get("/cihazlar")
def cihazlar():
    """UI'nin CPU/GPU seçeneğini göstermesi için kullanılabilir cihazları bildirir."""
    return {
        "cpu": True,
        "gpu_var": config.gpu_kullanilabilir(),
        "varsayilan": config.VARSAYILAN_CIHAZ,
    }


@app.get("/modeller")
def modeller():
    """LM Studio'nun OpenAI uyumlu /models ucundan model kimliklerini çeker."""
    try:
        r = httpx.get(f"{config.LM_STUDIO_BASE_URL}/models", timeout=10.0)
        r.raise_for_status()
        data = r.json()
        modeller = [m.get("id") for m in data.get("data", []) if m.get("id")]
        return {"modeller": modeller, "hata": None}
    except Exception as e:
        return {"modeller": [], "hata": f"LM Studio'ya ulaşılamadı: {e}"}


@app.post("/rag/olustur")
async def rag_olustur_ucu(
    dosyalar: list[UploadFile] = File(...),
    yontem: str = Form(config.YONTEM_SEMANTIC),
    model: str | None = Form(None),
    cihaz: str = Form(config.VARSAYILAN_CIHAZ),
):
    """Yüklenen belgeleri geçici dizine alır, RAG'lar ve sonuçları döner."""
    if yontem == config.YONTEM_SEMANTIC_LLM and not model:
        return {"sonuclar": [], "hata": "semantic_with_llm için model seçilmelidir."}

    if cihaz == config.CIHAZ_GPU and not config.gpu_kullanilabilir():
        return {"sonuclar": [], "hata": "GPU (CUDA) bulunamadı. Lütfen CPU seçin."}

    temp_dir = tempfile.mkdtemp(prefix="ragyukle_")
    yollar: list = []
    try:
        for dosya in dosyalar:
            ad = os.path.basename(dosya.filename or "dosya")
            hedef = os.path.join(temp_dir, ad)
            with open(hedef, "wb") as f:
                shutil.copyfileobj(dosya.file, f)
            yollar.append(hedef)

        sonuclar = ragOlustur.rag_olustur(yollar, yontem=yontem, model=model, cihaz=cihaz)
        return {"sonuclar": sonuclar, "hata": None}
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.get("/dokumanlar")
def dokumanlar():
    """Daha önce embedding yapılmış dokümanların özetini döner."""
    return {"dokumanlar": ragOlustur.listele()}


# ==========================================================
# DOĞRUDAN ÇALIŞTIRMA:  python rag_api.py
# ==========================================================
if __name__ == "__main__":
    host = os.environ.get("RAG_API_HOST", "0.0.0.0")
    port = int(os.environ.get("RAG_API_PORT", "8000"))
    print(f"REST API sunucusu: http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)

"""Metin listesini, seçilen LLM yardımıyla loop ile parçalar.

Akış:
- Her Document metni, LLM'in rahat işleyebileceği pencerelere bölünür.
- Her pencere için LLM'den metni anlam bütünlüğüne göre parçalara ayırması istenir.
- Dönen parçalar, kaynak metadata'sı korunarak yeni Document parçalarına çevrilir.

Embedding'in kendisi kaydetme aşamasında (Chroma) yapılır; bu modül LLM ile
anlamsal parçalamayı üstlenir. LLM, OpenAI uyumlu LM Studio API'sinden gelir.
"""
from langchain_core.documents import Document
from openai import OpenAI

import config

# LLM'e tek seferde gönderilecek metin penceresi (karakter).
PENCERE_BOYUTU = 6000

_AYIRAC = "---PARCA---"

_SISTEM_PROMPT = (
    "Sen bir metin bölümleme aracısın. Sana verilen metni, her parça tek bir "
    "konu/anlam bütünlüğü taşıyacak şekilde anlamlı parçalara ayır. "
    "Cümleleri bölme, paragraf bütünlüğünü koru. "
    f"Her parçayı tam olarak '{_AYIRAC}' satırı ile ayır. "
    "Açıklama, başlık veya numara ekleme; yalnızca parçaları ve aralarına ayıracı yaz."
)


def _llm_client() -> OpenAI:
    return OpenAI(base_url=config.LM_STUDIO_BASE_URL, api_key=config.LM_STUDIO_API_KEY)


def _pencereye_bol(metin: str, boyut: int = PENCERE_BOYUTU):
    for i in range(0, len(metin), boyut):
        yield metin[i:i + boyut]


def embedding_parcalari_olustur_llm(documents: list, model: str) -> list:
    """Document listesini seçilen LLM ile parçalar ve parça listesini döner.

    model: LM Studio'dan seçilen model kimliği (örn. "/v1/models" listesinden).
    """
    if not model:
        raise ValueError("semantic_with_llm yöntemi için bir model seçilmelidir.")

    client = _llm_client()
    sonuc_parcalar: list = []

    for doc in documents:
        metin = (doc.page_content or "").strip()
        if not metin:
            continue

        for pencere in _pencereye_bol(metin):
            yanit = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": _SISTEM_PROMPT},
                    {"role": "user", "content": pencere},
                ],
                temperature=0,
            )
            icerik = (yanit.choices[0].message.content or "").strip()

            parcalar = [p.strip() for p in icerik.split(_AYIRAC) if p.strip()]
            if not parcalar:
                # LLM ayıraç koymadıysa pencereyi tek parça olarak al.
                parcalar = [pencere.strip()]

            for parca in parcalar:
                sonuc_parcalar.append(
                    Document(page_content=parca, metadata=dict(doc.metadata))
                )

    return sonuc_parcalar

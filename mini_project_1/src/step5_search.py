"""KROK 5: Wyszukuj po znaczeniu

CEL
    Umieść wszystkie fragmenty dokumentów (ang. chunks) i ich wektory
    w bazie wektorowej (ang. vector store)
    i znajdź chunki, które najlepiej odpowiadają na pytanie, nawet gdy pytanie
    używa innych słów. Następnie samodzielnie
    oblicz miarę podobieństwa, aby poznać zasadę działania wyszukiwania.

WYNIK
    Trzy funkcje:

        store = build_vector_store(chunks, embeddings)

        search(store, "Kto musi zatwierdzić rabat 15% dla dużej sieci handlowej?", k=3)
        -> [(Document(page_content="...", metadata={"chunk_id": "POL-001#002", ...}), 0.58),   <- najlepszy na początku
            (Document(page_content="...", metadata={"chunk_id": "POL-001#001", ...}), 0.58),
            (Document(page_content="...", metadata={"chunk_id": "POL-001#000", ...}), 0.54)]
           (pytanie testowe Q01; wyniki zaokrąglone do dwóch miejsc po przecinku)

        cosine_similarity([1, 0], [1, 1])   -> 0.7071

WYMAGANIA (sprawdzają je testy)
    - W vector store identyfikatorem każdego chunku jest jego metadata["chunk_id"].
    - search zwraca k par (chunk, wynik podobieństwa), od najlepszej. Z doc_type="policy"
      zwraca tylko chunki, których metadata["doc_type"] to "policy".
    - cosine_similarity(a, b) = dot(a, b) / (|a| * |b|) jako float Pythona. Musi
      dawać tę samą liczbę co wynik zwracany przez vector store. Wektor o długości zero -> ValueError.

ZALECANE NARZĘDZIA
    InMemoryVectorStore z LangChain (similarity_search_with_score) i NumPy do
    obliczenia podobieństwa kosinusowego. Przykłady: „Przybornik” w mini_project_1/README.md.

NA KONIEC SPRAWDŹ KOD POLECENIEM
    uv run pytest mini_project_1/tests/test_step5_search.py -v
"""

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore


def build_vector_store(chunks: list[Document], embeddings: Embeddings) -> InMemoryVectorStore:
    store = InMemoryVectorStore(embedding=embeddings)
    store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
    return store


def search(store: InMemoryVectorStore, question: str, k: int, doc_type: str | None = None) -> list[tuple[Document, float]]:
    doc_filter = (lambda d: d.metadata["doc_type"] == doc_type) if doc_type else None
    return store.similarity_search_with_score(question, k=k, filter=doc_filter)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    u, v = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    norm_u, norm_v = np.linalg.norm(u), np.linalg.norm(v)
    if norm_u == 0 or norm_v == 0:
        raise ValueError("cosine_similarity: wektor o długości zero")
    return float(np.dot(u, v) / (norm_u * norm_v))

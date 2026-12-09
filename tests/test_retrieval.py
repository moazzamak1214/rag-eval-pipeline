import math
from pathlib import Path

import pytest

from ragkit.documents import Document, chunk_document, chunk_documents, load_documents
from ragkit.retrievers import BM25Retriever, HybridRetriever, TfidfRetriever, build_retriever
from ragkit.text import split_sentences, stem, tokenize

CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus"


def test_tokenize_removes_stop_words_and_stems():
    assert tokenize("The models are evaluating datasets") == ["model", "evaluat", "dataset"]


def test_stem_keeps_short_and_ss_words():
    assert stem("class") == "class"
    assert stem("bias") == "bias"
    assert stem("models") == "model"


def test_split_sentences():
    text = "First sentence. Second one! Is this third? Yes 4 is a number."
    assert split_sentences(text) == [
        "First sentence.",
        "Second one!",
        "Is this third?",
        "Yes 4 is a number.",
    ]


def test_chunking_respects_size_and_overlap():
    doc = Document("d", "D", " ".join(f"Sentence number {i} has five words." for i in range(10)))
    chunks = chunk_document(doc, max_words=12, overlap_sentences=1)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text.split()) <= 12
    # consecutive chunks share their boundary sentence
    assert chunks[0].text.split(". ")[-1].rstrip(".") in chunks[1].text
    assert [c.id for c in chunks] == [f"d#{i}" for i in range(len(chunks))]


def test_chunking_handles_a_sentence_longer_than_the_limit():
    doc = Document("d", "D", "word " * 50 + ". Short one.")
    chunks = chunk_document(doc, max_words=10)
    assert chunks  # terminates and keeps the long sentence as its own chunk


def test_load_documents_reads_titles():
    docs = load_documents(CORPUS)
    assert len(docs) == 12
    titles = {d.id: d.title for d in docs}
    assert titles["data_leakage"] == "Data Leakage"


def test_load_documents_missing_folder():
    with pytest.raises(FileNotFoundError):
        load_documents("does/not/exist")


@pytest.fixture(scope="module")
def chunks():
    return chunk_documents(load_documents(CORPUS))


@pytest.mark.parametrize("cls", [BM25Retriever, TfidfRetriever, HybridRetriever])
def test_retrievers_find_the_obvious_document(cls, chunks):
    retriever = cls().index(chunks)
    hits = retriever.search("What is reciprocal rank fusion in hybrid retrieval?", k=3)
    assert hits[0].chunk.doc_id == "rag"
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_bm25_idf_is_non_negative(chunks):
    retriever = BM25Retriever().index(chunks)
    assert all(v >= 0 for v in retriever.idf.values())


def test_bm25_matches_hand_computed_score():
    docs = [Document("a", "a", "cat cat dog."), Document("b", "b", "dog bird.")]
    retriever = BM25Retriever(k1=1.5, b=0.75).index(chunk_documents(docs))
    hit = retriever.search("cat", k=1)[0]
    # n=2, df(cat)=1 -> idf = ln(1 + 1.5/1.5) = ln 2 ; doc a length 3 (+ title "a" is a stop word)
    lengths = retriever.lengths
    avg = sum(lengths) / 2
    norm = 1.5 * (1 - 0.75 + 0.75 * lengths[0] / avg)
    expected = math.log(2) * 2 * 2.5 / (2 + norm)
    assert hit.chunk.doc_id == "a"
    assert hit.score == pytest.approx(expected)


def test_tfidf_scores_are_cosine_similarities(chunks):
    retriever = TfidfRetriever().index(chunks)
    for hit in retriever.search("overfitting regularisation dropout", k=5):
        assert 0 < hit.score <= 1 + 1e-9


def test_no_hits_for_unrelated_query(chunks):
    assert BM25Retriever().index(chunks).search("zzzz qqqq", k=3) == []


def test_build_retriever_unknown():
    with pytest.raises(ValueError):
        build_retriever("dense-magic")

import numpy as np
import pytest

from localmind.config import RERANKER_MODEL, selected_reranker
from localmind.db import LocalMindDB
from localmind.embeddings import EmbeddingService, normalize_vectors
from localmind.ui import SearchWorker
from localmind.vector_index import LocalVectorIndex
from test_result_lifecycle import screen  # noqa: F401


BASE = "BAAI/bge-reranker-base"


def test_query_cache_is_private_to_encoder_and_never_reuses_documents(monkeypatch):
    encoder = EmbeddingService(force_hash=True)
    backend = encoder._ensure_backend()
    encode = backend.encode
    calls = []
    def counted(texts, *, is_query=False):
        calls.append((tuple(texts), is_query))
        return encode(texts, is_query=is_query)
    monkeypatch.setattr(backend, "encode", counted)
    first = encoder.encode_queries(["合同", "采购"])
    expected = first.copy()
    first[:] = 19
    np.testing.assert_array_equal(encoder.encode_queries(["合同", "采购"]), expected)
    encoder.encode_documents(["合同", "采购"])
    encoder.encode_queries(["采购", "合同"])
    assert calls == [(("合同", "采购"), True), (("合同", "采购"), False), (("采购", "合同"), True)]
    assert all(isinstance(key, bytes) for key in encoder._last_query_batch[2])
    other = EmbeddingService(force_hash=True)
    assert other._last_query_batch is None


def test_switch_reranker_keeps_hot_search_service(tmp_path):
    worker = SearchWorker(str(tmp_path / "index.db"), str(tmp_path / "models"), "cpu")
    try:
        service = worker._service_for("hybrid")
        embed, index = service.embedding_service, service.vector_index
        worker.configure_reranker(BASE, "onnx")
        assert service is worker.service and (service.embedding_service, service.vector_index) == (embed, index)
        assert service.reranker_service.model_name == BASE
        assert service.reranker_service.runtime_request == "onnx" and not service.reranker_service._load_attempted
        worker.configure({"cache_dir": str(tmp_path / "new-cache"), "reranker_runtime": "cpu"})
        assert worker.reranker_service.model_name == BASE
        assert selected_reranker("../../not-a-model") == RERANKER_MODEL
    finally:
        worker.close()


def test_model_choice_is_saved_without_enabling_or_reindexing(screen):
    _, window, db, *_ = screen
    original = db.index_revisions()
    window.enable_reranker.setChecked(False)
    window.reranker_model_combo.setCurrentIndex(window.reranker_model_combo.findData(BASE))
    assert window.reranker_model == db.get_setting("reranker_model") == BASE
    assert not window.enable_reranker.isChecked() and db.index_revisions() == original
    assert "未开启" in window.runtime_status_label.text()
    assert window._current_search_request().reranker_model is None
    window.enable_reranker.setChecked(True)
    assert window._current_search_request().reranker_model == BASE
    assert "下次搜索" in window.runtime_status_label.text()


def test_library_disk_usage_includes_active_sqlite_journal(tmp_path):
    db = LocalMindDB(tmp_path / "localmind.db")
    try:
        db.set_setting("written_to_wal", "confirmed")
        assert (tmp_path / "localmind.db-wal").stat().st_size > 0
        assert db.stats().db_size_bytes == sum(p.stat().st_size for p in tmp_path.glob("localmind.db*"))
    finally:
        db.close()


@pytest.mark.parametrize("allowed_count", [0, 4, 39, 40, 96, 120])
def test_filtered_vectors_agree_with_exhaustive_ranking(allowed_count):
    rng = np.random.default_rng(179)
    vectors = rng.standard_normal((120, 32), dtype="float32")
    ids = list(range(501, 621))
    index = LocalVectorIndex()
    index.rebuild(ids, vectors)
    query = rng.standard_normal(32, dtype="float32")
    allowed = set(ids[:allowed_count]) | {37, 999}
    groups = {cid: str(cid // 4) for cid in ids}
    scores = normalize_vectors(vectors) @ normalize_vectors(query)[0]
    reference = sorted(((cid, scores[i]) for i, cid in enumerate(ids) if cid in allowed),
                       key=lambda row: (-row[1], row[0]))
    for diverse in (False, True):
        expected, seen = [], set()
        for cid, score in reference:
            if not diverse or groups[cid] not in seen:
                expected.append((cid, score))
                seen.add(groups[cid])
        actual = index.search(query, limit=12, allowed_ids=allowed, target_groups=groups if diverse else None, per_target=1)
        assert [cid for cid, _ in actual] == [cid for cid, _ in expected[:12]]
        np.testing.assert_allclose([s for _, s in actual], [s for _, s in expected[:12]], atol=1e-6)

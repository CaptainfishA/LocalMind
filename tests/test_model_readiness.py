from pathlib import Path
import threading

import numpy as np
import pytest
from PySide6.QtCore import QThreadPool

from localmind import cache_manager
from localmind.db import LocalMindDB
from localmind.desktop import cache_usage
from localmind.indexer import IndexingService
from localmind.ocr import OcrService, forget_ocr_check, ocr_check_text, record_ocr_check
from localmind.vector_index import LocalVectorIndex
from test_result_lifecycle import screen, wait_for  # noqa: F401


def test_unrelated_scan_preserves_real_ocr_observation(tmp_path):
    db = LocalMindDB(tmp_path / "index.db")
    cache = tmp_path / "cache"
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "notes.txt").write_text("验收范围", encoding="utf-8")
    try:
        db.set_setting("ocr_runtime_status", "ready")  # Legacy evidence has no known location.
        assert "尚未检查" in ocr_check_text(db, cache, True)[0]
        record_ocr_check(db, cache, "ready")
        for enabled in (True, False):
            worker = IndexingService(db, ocr_service=OcrService(cache_dir=cache, enabled=enabled))
            worker.scan_and_index([docs], include_embeddings=False)
            assert "检查通过" in ocr_check_text(db, cache, enabled)[0]
        other = tmp_path / "elsewhere"
        assert "尚未检查" in ocr_check_text(db, other, True)[0]
        record_ocr_check(db, other, "error", "模型不完整")
        assert ocr_check_text(db, other, True) == ("上次初始化失败", "模型不完整")
        forget_ocr_check(db, cache)
        assert "尚未检查" in ocr_check_text(db, cache, True)[0]
        assert "失败" in ocr_check_text(db, other, True)[0]
    finally:
        db.close()


@pytest.mark.parametrize("default", [True, False])
def test_existing_unmarked_cache_is_usable_but_not_owned(tmp_path, default, monkeypatch):
    cache = tmp_path / "existing"
    cache.mkdir()
    original = cache / "other-tool.txt"
    original.write_text("keep")
    if default:
        monkeypatch.setattr(cache_manager, "default_model_cache_dir", lambda: cache)
    assert cache_manager.prepare_model_cache_dir(None if default else cache) == cache
    assert not (cache / cache_manager.CACHE_MARKER).exists()
    with pytest.raises(ValueError, match="专用缓存"):
        cache_manager.clear_model_cache(cache)
    assert original.read_text() == "keep"


def test_empty_index_never_requests_a_native_backend(monkeypatch):
    attempts = []
    monkeypatch.setattr(LocalVectorIndex, "_faiss", property(lambda self: attempts.append(1)))
    index = LocalVectorIndex()
    index.rebuild([], np.empty((0, 512), dtype="float32"))
    assert not attempts
    index.rebuild([9], np.array([[1, 0]], dtype="float32"))
    assert attempts and index.search(np.array([1, 0])) == [(9, 1.0)]


def test_cache_measurement_is_on_demand_and_stale_results_do_not_leak(screen, tmp_path, monkeypatch):
    app, window, *_ = screen
    started, release = threading.Event(), threading.Event()
    calls = []
    def measure(path):
        calls.append((path, threading.get_ident()))
        started.set()
        release.wait(5)
        return cache_manager.CacheStats(Path(path), 13, 1024)
    monkeypatch.setattr(cache_usage, "model_cache_stats", measure)
    window.tabs.setCurrentIndex(3)
    window.refresh_stats()
    view = window.cache_usage
    assert not calls
    try:
        view.measure.click()
        wait_for(app, started.is_set)
        assert calls == [(window.cache_dir, calls[0][1])] and calls[0][1] != threading.get_ident()
        assert not view.measure.isEnabled()
        view.reset(tmp_path / "new")
    finally:
        release.set()
    assert QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    assert not view.note.text() and view.measure.isEnabled()
    view.measure.click()
    wait_for(app, lambda: view.measure.isEnabled())
    assert "13 个文件" in view.note.text() and calls[-1][0] == tmp_path / "new"


def test_model_page_separates_ocr_preference_from_check(screen):
    _, window, *_ = screen
    record_ocr_check(window.db, window.cache_dir, "ready")
    window.enable_ocr.setChecked(False)
    window.refresh_stats()
    assert window.ocr_runtime_label.text() == "扫描时已关闭 · 上次检查通过"
    window.enable_ocr.setChecked(True)
    assert window.ocr_runtime_label.text() == "上次检查通过"

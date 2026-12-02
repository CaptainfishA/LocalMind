import pytest
from PySide6.QtWidgets import QMessageBox

from localmind.reranker import RerankerService
from localmind.searcher import SearchService
from test_result_lifecycle import screen, wait_for  # noqa: F401
from test_weflow_v04 import index_file


def show_candidates(screen, tmp_path):
    app, window, db, *_ = screen
    for i in range(8):
        index_file(db, tmp_path / f"报价单-{i}.txt", f"采购资料，供应商第 {i} 次报价")
    window.scope_filter.setCurrentIndex(window.scope_filter.findData("files"))
    window.search_input.setText("采购资料")
    window.run_search()
    wait_for(app, lambda: not window.search_busy)
    assert window.quick_rank_button.isVisible() and window.quick_rank_button.isEnabled()
    return app, window, db


def test_quick_rank_undo_and_next_search_restore_budget(screen, tmp_path, monkeypatch):
    app, window, db = show_candidates(screen, tmp_path)
    ranks = []
    monkeypatch.setattr(RerankerService, "prepare_cached", lambda _: True)
    def score(self, query, passages):
        ranks.append(len(passages))
        return [.9] * len(passages)
    monkeypatch.setattr(RerankerService, "rerank", score)
    order = [r.file_id for r in window.results]
    window.result_table.selectRow(2)
    selected = window.selected_result().file_id
    window.quick_rank_button.click()
    wait_for(app, lambda: not window.search_busy)
    assert ranks == [4] and window.selected_result().file_id == selected
    assert window.quick_rank_button.text() == "恢复原排序" and "精排 4 段" in window.search_status.text()
    assert not window.enable_reranker.isChecked() and db.get_setting("reranker_enabled") == "0"
    assert window.expand_results_button.isEnabled()
    window.expand_search()
    wait_for(app, lambda: not window.search_busy)
    assert ranks == [4, 4] and window._displayed_request.quick_rank
    window.quick_rank_button.click()
    wait_for(app, lambda: not window.search_busy)
    assert [r.file_id for r in window.results] == order and ranks == [4, 4]
    assert window.quick_rank_button.text() == "精排一次"
    window.enable_reranker.setChecked(True)
    window.run_search()
    wait_for(app, lambda: not window.search_busy)
    assert ranks[-1] > 4 and not window.quick_rank_button.isVisible()


@pytest.mark.parametrize("accept", [False, True])
def test_cache_miss_requires_consent_and_never_changes_default(screen, tmp_path, monkeypatch, accept):
    app, window, db = show_candidates(screen, tmp_path)
    before = list(window.results)
    probes, asked, scores = [], [], []
    def probe(self):
        probes.append(1)
        return False
    monkeypatch.setattr(RerankerService, "prepare_cached", probe)
    def question(*args):
        asked.append(True)
        return QMessageBox.StandardButton.Yes if accept else QMessageBox.StandardButton.No
    monkeypatch.setattr(QMessageBox, "question", question)
    monkeypatch.setattr(RerankerService, "rerank",
                        lambda self, q, p: scores.append(len(p)) or [.6] * len(p))
    window.toggle_quick_rank()
    wait_for(app, lambda: not window.search_busy)
    assert len(probes) == len(asked) == 1
    assert scores == ([4] if accept else [])
    assert window._displayed_request.quick_rank == accept
    if not accept:
        assert window.results == before
    assert db.get_setting("reranker_enabled") == "0"


def test_quick_rank_refuses_changed_controls_and_stale_data(screen, tmp_path):
    _, window, db = show_candidates(screen, tmp_path)
    window.search_input.setText("另一条查询")
    window.toggle_quick_rank()
    assert not window.search_busy
    window.search_input.setText("采购资料")
    index_file(db, tmp_path / "新文件.txt", "采购资料")
    window.toggle_quick_rank()
    assert not window.search_busy and not window.quick_rank_button.isEnabled()


def test_index_change_during_consent_does_not_resume_online(screen, tmp_path, monkeypatch):
    app, window, db = show_candidates(screen, tmp_path)
    previous = list(window.results)
    monkeypatch.setattr(RerankerService, "prepare_cached", lambda _: False)
    def updated(*args):
        index_file(db, tmp_path / "新报价.txt", "采购资料")
        return QMessageBox.StandardButton.Yes
    requests = []
    window.search_requested.connect(requests.append)
    monkeypatch.setattr(QMessageBox, "question", updated)
    window.toggle_quick_rank()
    wait_for(app, lambda: not window.search_busy)
    assert len(requests) == 1 and not requests[0].get("allow_download")
    assert previous == window.results and window._results_stale


def test_cache_probe_cannot_contact_hub_or_poison_a_retry(monkeypatch):
    service = RerankerService()
    def miss():
        assert service.local_files_only
        service._load_attempted = True
        return False
    monkeypatch.setattr(service, "_ensure_model", miss)
    assert not service.prepare_cached()
    assert not service._load_attempted and not service.local_files_only


@pytest.mark.parametrize("value", [0, -3, 101, True, 1.5])
def test_explicit_budget_cannot_silently_change(value):
    with pytest.raises(ValueError, match="rerank_top_k"):
        SearchService(None, rerank_top_k=value)

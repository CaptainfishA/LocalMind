"""Local library interactions at the two supported window widths."""
import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent

from localmind.desktop.folders import FOLDER_HEIGHT, META, refresh_jobs
from test_result_lifecycle import screen  # noqa: F401


def test_drop_registers_only_new_folders_and_never_moves_them(screen, tmp_path):
    app, window, db, *_ = screen
    window.tabs.setCurrentIndex(2)
    page = window.tabs.currentWidget()
    assert not window.scan_button.isEnabled() and window.folder_list.isHidden()
    folders = [tmp_path / name for name in ("档案", "报价")]
    for folder in folders:
        folder.mkdir()
    doc = folders[0] / "说明.txt"
    doc.write_text("原文件", encoding="utf-8")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(p)) for p in [*folders, doc, folders[0]]]
                 + [QUrl("https://example.invalid/not-a-folder")])
    actions = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction
    move_only = QDragEnterEvent(QPoint(10, 10), Qt.DropAction.MoveAction, mime, Qt.MouseButton.LeftButton,
                                Qt.KeyboardModifier.NoModifier)
    app.sendEvent(page.viewport(), move_only)
    assert not move_only.isAccepted()
    for _ in range(2):
        drag = QDragEnterEvent(QPoint(10, 10), actions, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        app.sendEvent(page.viewport(), drag)
        drop = QDropEvent(QPointF(10, 10), actions, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        app.sendEvent(page.viewport(), drop)
        assert drag.isAccepted() and drop.isAccepted() and drop.dropAction() == Qt.DropAction.CopyAction
    assert window.folder_list.paths() == [str(p) for p in folders]
    assert set(db.list_watched_folders()) == set(window.folder_list.paths())
    assert doc.read_text(encoding="utf-8") == "原文件"
    assert window.scan_thread is None and window.scan_button.isEnabled()
    window.folder_list.setCurrentRow(0)
    window.remove_folder()
    assert doc.exists() and window.folder_list.paths() == [str(folders[1])]


@pytest.mark.parametrize("width,columns", [(980, 2), (1380, 3)])
def test_folder_grid_wraps_scrolls_and_keeps_task_controls_clear(screen, tmp_path, width, columns):
    app, window, *_ = screen
    window.resize(width, 650)
    window.tabs.setCurrentIndex(2)
    window.add_folder_paths([str(tmp_path / f"同名项目 {i}" / "材料") for i in range(11)])
    for _ in range(3):
        app.processEvents()
    grid = window.folder_list
    rect = lambda i: grid.visualItemRect(grid.item(i))
    assert rect(0).top() == rect(columns - 1).top()
    assert rect(columns).top() == rect(0).top() + FOLDER_HEIGHT
    assert grid.verticalScrollBar().maximum() > 0 and grid.horizontalScrollBar().maximum() == 0
    assert grid.mapTo(window, grid.rect().bottomLeft()).y() < window.log_toggle.mapTo(window, QPoint()).y()
    grid.scrollToItem(grid.item(10))
    app.processEvents()
    assert grid.viewport().rect().contains(rect(10).center())


def test_timeline_preserves_no_change_failures_and_unfinished_runs(screen, tmp_path):
    _, window, db, *_ = screen
    folder = str(tmp_path / "交付")
    for status, errors in (("done", 0), ("done_with_errors", 2), ("failed", 1), ("cancelled", 0)):
        job = db.create_scan_job(folder)
        db.finish_scan_job(job, status=status, files_seen=7, files_indexed=0, errors=errors)
    refresh_jobs(window)
    events = window.job_history
    assert events.count() == 4
    assert events.item(0).data(META)[0] == "cancelled"
    assert "2 个错误" in events.item(2).data(META)[1]
    assert "无需更新" in events.item(3).data(META)[1]
    db.create_scan_job(folder)
    refresh_jobs(window)
    assert events.count() == 4 and "未结束" in events.item(0).data(Qt.ItemDataRole.AccessibleDescriptionRole)

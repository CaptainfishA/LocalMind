import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from localmind.chat_indexing import content_status
from localmind.chat_timeline import discussions, window as timeline
from localmind.chats import ChatMessage, ChatStore
from localmind.db import LocalMindDB
from localmind.models import OcrResult, SearchQuery
from localmind.ocr import OcrService
from localmind.offline_import import import_wuuud, last_export
from localmind.reranker import RerankerService
from localmind.searcher import SearchService
from localmind.wechat_files import AttachmentLocator
from localmind.weflow import WeFlowError
from localmind.wuuud_export import KIND, MARKER, WuuudReader, open_export


BIG = 2**63 + 123
DOC = "media/files/plan.txt"
IMAGE = "media/images/sample.png"
XML = '<recordinfo><datalist count="1"><dataitem datatype="1"><sourcename>乙</sourcename><datadesc>秋季预算审定</datadesc></dataitem></datalist></recordinfo>'


def message(i, kind="text", text="开会", **kw):
    return dict(serverId=BIG + i, createTime=1710000000 + i, senderDisplayName="甲",
                senderUsername="a", isSent=False, renderType=kind, content=text, **kw)


def rows():
    return [
        message(1, "file", "方案附件", title="方案.txt", offlineMedia=[{"kind": "file", "path": DOC}]),
        message(2, "image", "[图片]", imageMd5="f"*32, offlineMedia=[{"kind": "image", "path": IMAGE, "md5": "f"*32}]),
        message(3, "quote", "老厂房窗口改造", quoteServerId=BIG + 1, quoteContent="方案附件", quoteUsername="a"),
        message(4, "chatHistory", "讨论记录", recordItem=XML),
        message(5, "chatHistory", "分项纪要摘要", recordItem="<recordinfo><broken>"),
    ]


def write_export(root, conversations=None, account="test-owner", files=None):
    if conversations is None:
        conversations = {"room": rows()}
    files = files if files is not None else {DOC: "反射涂层脉冲测量数据".encode(), IMAGE: b"image-fixture"}
    manifest = dict(schemaVersion=1, artifactType="wechat-chat-incremental-folder",
                    account=account, config={"format": "json", "privacyMode": False}, files={}, conversations={})

    def write(rel, data):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        manifest["files"][rel] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    for rel, raw in files.items():
        write(rel, raw)
    for i, (username, messages) in enumerate(conversations.items()):
        directory = f"conversations/session{i}"
        manifest["conversations"][f"opaque-{i}"] = {"directory": directory, "displayName": username,
                                                    "messageCount": len(messages), "isGroup": username == "room",
                                                    "meta": {"username": username}}
        data = dict(schemaVersion=1, account=account, conversation={"username": username, "displayName": "项目"},
                    messages=messages)
        write(directory + "/messages.json", json.dumps(data, ensure_ascii=False).encode())
    (root / MARKER).write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return root


@pytest.fixture
def db(tmp_path):
    db = LocalMindDB(tmp_path / "test.db")
    yield db
    db.close()


def run(db, root, **kw):
    return import_wuuud(db, root, cache_dir=db.db_path.parent / "models", **kw)


def search_service(db):
    return SearchService(db, retrieval_mode="keyword", reranker_service=RerankerService(enabled=False))


def test_offline_file_search_and_transcript(db, tmp_path):
    root = write_export(tmp_path / "pilot" / "wrapper", {"room": rows(), "direct": [rows()[0]]})
    report = run(db, root.parent)
    assert (report["conversations"], report["received"], report["located"], report["ready"]) == (2, 6, 3, 1)
    assert report["partial_forwards"] == 1 and not report["unavailable"] and not report["errors"]
    assert len(ChatStore(db).attachments(media_filter="documents")) == 2
    assert len(ChatStore(db).attachments(media_filter="images")) == 1
    assert db.conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] == 0
    # Two chats have the same display name and message ID, but a quote only links within one chat.
    assert db.conn.execute("""SELECT COUNT(*) FROM chat_messages m JOIN chat_messages q
        ON q.source_id=m.source_id AND q.external_id=m.reply_to""").fetchone()[0] == 1
    fwd = db.conn.execute("SELECT forward_json FROM chat_messages WHERE external_id=?", (str(BIG+4),)).fetchone()
    assert json.loads(fwd[0])[0]["body"] == "秋季预算审定"
    service = search_service(db)
    for evidence, term in (("content", "反射涂层脉冲"), ("chat", "老厂房窗口改造")):
        result = service.search(SearchQuery(term, scope="chat_files", evidence=evidence, infer_dates=False))[0]
        assert result.path == str(root / DOC)
    groups, _ = discussions(db.db_path, result)
    page = timeline(db.db_path, result, groups[0])
    assert any(str(BIG+3) == r["external_id"] and r["quote_body"] == "方案附件" for r in page.rows)
    locator = AttachmentLocator(db, cache_dir=tmp_path, client_factory=lambda: pytest.fail("unexpected Alpha connection"))
    for a in ChatStore(db).attachments():
        assert Path(locator.locate(a["id"])["path"]).is_file()


def test_reimport_move_narrower_and_remove(db, tmp_path):
    root = write_export(tmp_path / "first")
    first = run(db, root)
    original = db.conn.execute("SELECT id FROM chat_sources").fetchone()[0]
    same = run(db, root)
    assert same["updated_units"] == 0 and same["reused_units"] == first["updated_units"] and not same["changed"]
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    run(db, copy)
    row = ChatStore(db).attachments(media_filter="documents")[0]
    assert row["local_path"] == str(copy / DOC)
    assert db.get_file(row["file_id"])["path"] == str(copy / DOC)
    write_export(copy, {"room": [message(6, text="追加验收计划")]})
    changed = run(db, copy)
    assert changed["updated_units"] > 0
    assert [(s["id"], s["messages"]) for s in ChatStore(db).sources()] == [(original, 6)]
    ChatStore(db).remove_source(original)
    assert not db.conn.execute("SELECT 1 FROM offline_import_state").fetchone()
    assert run(db, copy)["received"] == 1
    db.set_setting("wuuud_last_export", str(copy))
    db.clear_index()
    assert not db.get_setting("wuuud_last_export") and not ChatStore(db).sources()
    assert (copy / DOC).is_file()


def test_tamper_missing_repair_and_account_isolation(db, tmp_path):
    root = write_export(tmp_path / "export")
    assert run(db, root)["ready"] == 1
    attachment_id = ChatStore(db).attachments(media_filter="documents")[0]["id"]
    saved = (root / DOC).read_bytes()
    (root / DOC).write_bytes(b"X" * len(saved))
    with pytest.raises(WeFlowError):
        AttachmentLocator(db, cache_dir=tmp_path).locate(attachment_id)
    (root / IMAGE).unlink()
    damaged = run(db, root)
    assert damaged["unavailable"] == 2 and damaged["located"] == 0 and damaged["ready"] == 0
    assert not db.conn.execute("SELECT 1 FROM chat_attachment_locations").fetchone()
    write_export(root)
    repaired = run(db, root)
    assert repaired["unavailable"] == 0 and repaired["ready"] == 1
    assert ChatStore(db).attachments(media_filter="documents")[0]["id"] == attachment_id
    other = write_export(tmp_path / "other", account="other-owner")
    run(db, other, documents=False)
    assert len({s["source_key"] for s in ChatStore(db).sources()}) == 2


@pytest.mark.parametrize("rel", ["../secret.txt", "media/../secret.txt", "C:/outside.txt", "//server/share/file",
                                 "media/files/name:stream", "media/files/CON.txt", "media/C:/outside.txt",
                                 "media/C:outside.txt", "media\\files\\bad"])
def test_media_paths_cannot_escape(db, tmp_path, rel):
    root = write_export(tmp_path / "export", {"room": [message(1, "file", title="doc.txt",
                                offlineMedia=[{"kind": "file", "path": rel}])]})
    marker = root / MARKER
    m = json.loads(marker.read_bytes())
    m["files"][rel] = m["files"][DOC]
    marker.write_text(json.dumps(m), encoding="utf-8")
    result = run(db, root)
    assert result["unavailable"] == 1 and not result["located"] and not result["errors"]
    assert not db.conn.execute("SELECT 1 FROM chat_attachment_locations").fetchone()


def test_bad_manifest_or_conversation_keeps_other_sources(db, tmp_path):
    root = write_export(tmp_path / "exports" / "a", {"bad": rows(), "ok": [message(1)]})
    (root / "conversations/session0/messages.json").write_bytes(b"{}")
    r = run(db, root)
    assert len(r["errors"]) == 1 and r["conversations"] == r["received"] == 1
    write_export(root.parent / "b")
    with pytest.raises(ValueError, match="一个"):
        open_export(root.parent)
    m = json.loads((root / MARKER).read_bytes())
    m["config"]["privacyMode"] = True
    (root / MARKER).write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="匿名"):
        open_export(root)


def test_optional_ocr_can_be_added_without_rebuilding_chats(db, tmp_path):
    class OCR(OcrService):
        def ocr_image(self, path, *, page_no=None):
            return OcrResult("遥感卫星图像坐标", "done", confidence=.99)
    root = write_export(tmp_path / "export")
    assert not run(db, root, documents=False)["ready"]
    assert run(db, root, images=True, documents=False, ocr_service=OCR(cache_dir=tmp_path))["ready"] == 1
    service = search_service(db)
    hits = service.search(SearchQuery("遥感卫星图像坐标", scope="chat_files", evidence="content"))
    assert hits[0].path == str(root / IMAGE) and hits[0].is_ocr


def test_large_offline_conversation_and_batch_rollback(db, tmp_path):
    n = 20001
    root = write_export(tmp_path / "large", {"group": [message(i) for i in range(n)]}, files={})
    r = run(db, root, documents=False)
    assert r["conversations"] == 1 and r["received"] == n and not r["errors"]
    reader = WuuudReader(root)
    store = ChatStore(db)
    source = store.sources()[0]
    class BadSecondBatch:
        active_model_name = "fixture"
        calls = 0
        def encode_documents(self, texts):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("model interrupted")
            return np.ones((len(texts), 2), dtype="float32")
    with pytest.raises(RuntimeError, match="interrupted"):
        store.ingest(platform="wechat", account=reader.account, conversation="项目", kind=KIND, source_key=source["source_key"],
                     messages=[ChatMessage("new", "未提交的消息")], embedding_service=BadSecondBatch())
    assert store.sources()[0]["messages"] == n and not db.conn.execute("SELECT 1 FROM vectors").fetchone()
    assert not db.conn.execute("SELECT 1 FROM chat_messages WHERE external_id='new'").fetchone()


def test_pause_between_sources_and_large_attachment_limit(db, tmp_path, monkeypatch):
    root = write_export(tmp_path / "export", {"a": rows(), "b": rows()})
    stop = False
    def progress(text):
        nonlocal stop
        if "校验导出会话 2/" in text:
            stop = True
    partial = run(db, root, progress=progress, should_cancel=lambda: stop)
    assert partial["cancelled"] and partial["conversations"] == 1 and len(ChatStore(db).sources()) == 1
    monkeypatch.setattr("localmind.offline_import.MAX_FILE_SIZE_BYTES", 2)
    monkeypatch.setattr("localmind.chat_indexing.MAX_FILE_SIZE_BYTES", 2)
    finished = run(db, root)
    assert finished["reused_conversations"] == 1 and finished["oversized"] == 2 and not finished["ready"]
    a = ChatStore(db).attachments(media_filter="documents")[0]
    assert "正文上限" in content_status(a)
    assert AttachmentLocator(db, cache_dir=tmp_path).locate(a["id"])["path"] == str(root / DOC)


def test_conversation_and_locations_share_a_checkpoint_transaction(db, tmp_path, monkeypatch):
    from localmind import offline_import
    root = write_export(tmp_path / "export")
    def fail(*args):
        raise ValueError("simulated interruption during binding")
    monkeypatch.setattr(offline_import, "_locations", fail)
    report = run(db, root)
    assert report["errors"] and not report["conversations"]
    for table in ("chat_sources", "chat_messages", "chat_units", "chunks", "chat_attachments",
                  "chat_attachment_locations", "offline_import_state", "chunk_fts"):
        assert db.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_selection_reads_only_chosen_conversations_and_never_expands(db, tmp_path):
    root = write_export(tmp_path / "export", {"room": rows(), "omitted": [message(22)], "empty": []})
    (root / "conversations/session1/messages.json").unlink()
    reader = WuuudReader(root)
    selected, omitted, empty = reader.catalog()
    scope = {"account": reader.account_key, "keys": [selected[0], empty[0]]}
    r = run(db, root, scope=scope)
    assert (r["received"], r["conversations"], r["empty_conversations"], r["errors"]) == (5, 1, 1, [])
    write_export(root, {"room": rows() + [message(10)], "omitted": [message(22)], "empty": [], "new": rows()})
    r = run(db, root, scope=scope)
    assert r["received"] == 6 and len(ChatStore(db).sources()) == 1
    for invalid in [[], [selected[0], "absent"]]:
        with pytest.raises(ValueError, match="范围"):
            run(db, root, scope={**scope, "keys": invalid})
    with pytest.raises(ValueError, match="账号"):
        run(db, root, scope={**scope, "account": "different"})
    write_export(root, {"replacement": rows(), "omitted": [], "empty": []})
    with pytest.raises(ValueError, match="重新选择"):
        run(db, root, scope=scope)


def test_missing_extension_requires_verified_bytes(db, tmp_path):
    raw = "季度结算核对".encode()
    check = {"fileMd5": hashlib.md5(raw).hexdigest(), "fileSize": str(len(raw))}
    unknown = "media/files/archive.bin"
    def file(i, title, rel=DOC, **fields):
        return message(i, "file", title=title, offlineMedia=[{"kind": "file", "path": rel}], **fields)
    chat = [file(1, "季度结算", **check), file(2, "声称是.pdf", **check), file(3, "未知附件", unknown, **check),
            file(4, "缺少哈希", fileSize=len(raw)), file(5, "缺少大小", fileMd5=check["fileMd5"])]
    root = write_export(tmp_path / "export", {"room": chat}, files={DOC: raw, unknown: raw})
    r = run(db, root)
    assert (r["located"], r["ready"], r["media_issues"]) == (1, 1, {"file_mismatch": 4})
    a = ChatStore(db).attachments(media_filter="documents")
    assert [x["name"] for x in a if x["local_path"]] == ["季度结算.txt"]


def test_changed_copy_never_overwrites_parsed_content(db, tmp_path, monkeypatch):
    from localmind.indexer import IndexingService
    root = write_export(tmp_path / "export")
    assert run(db, root)["ready"] == 1
    path = str(root / DOC)
    before = dict(db.get_file_by_path(path))
    orig = IndexingService.index_paths
    def replace_before_parse(service, paths, **kw):
        Path(path).write_text("替换文件不可进入正文", encoding="utf-8")
        return orig(service, paths, **kw)
    monkeypatch.setattr(IndexingService, "index_paths", replace_before_parse)
    r = run(db, root)
    assert (r["ready"], r["content_issues"]) == (0, 1)
    assert dict(db.get_file_by_path(path)) == before
    assert not db.conn.execute("SELECT 1 FROM chunks WHERE chunk_text LIKE '%替换文件不可进入正文%'").fetchone()


def test_picker_filters_only_visible_rows_and_allows_cancel(qt_application):
    from localmind.desktop.export_scope import ExportScopeDialog
    chooser = ExportScopeDialog([("x", "设计组", 2, True), ("y", "设计讨论", 0, True), ("z", "会议纪要", 5, False)])
    chooser.show()
    try:
        assert chooser.keys() == ["x", "y", "z"]
        chooser.search.setText("设计")
        chooser.check_visible(False)
        assert chooser.keys() == ["z"]
        chooser.search.clear()
        chooser.check_visible(False)
        assert not chooser.keys() and not chooser.confirm.isEnabled()
        chooser.search.setText("会议")
        chooser.check_visible(True)
        assert chooser.keys() == ["z"] and chooser.confirm.isEnabled()
    finally:
        chooser.reject()
        chooser.deleteLater()


def test_attachment_lookup_filters_before_paging(db):
    from localmind.chats import Attachment
    items = [ChatMessage(str(i), "附件", attachments=[Attachment("唯一_%.pdf" if i == 0 else f"扫描{i}.jpg")])
             for i in range(505)]
    store = ChatStore(db)
    store.ingest(platform="wechat", source_key="fixture", account="a", conversation="b", messages=items)
    page1, page2 = store.attachments(limit=100), store.attachments(limit=100, offset=100)
    assert len(page1) == len(page2) == 100
    assert {r["id"] for r in page1}.isdisjoint(r["id"] for r in page2)
    assert [r["name"] for r in store.attachments(name="_%", media_filter="documents")] == ["唯一_%.pdf"]


@pytest.mark.parametrize("multiple", [False, True])
def test_desktop_offline_import_and_update(db, tmp_path, qt_application, monkeypatch, multiple):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QDialog, QFileDialog
    from localmind.desktop.export_scope import ExportScopeDialog
    from localmind.ui import MainWindow
    conversations = {"room": rows()}
    if multiple:
        conversations["unselected"] = [message(31)]
    root = write_export(tmp_path / "desktop-export", conversations)
    for key in ("privacy_accepted_v02", "wechat_offline_privacy_accepted"):
        db.set_setting(key, "1")
    for key in ("startup_scan", "monitor_enabled", "embedding_enabled", "ocr_enabled", "reranker_enabled"):
        db.set_setting(key, "0")
    db.set_setting("model_cache_dir", str(tmp_path / "cache"))
    window = MainWindow(db)
    panel = window.chat_panel
    captured = []
    panel.requested.connect(lambda payload: captured.append((payload.get("token", ""), payload["url"], payload["kind"])))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(root))
    selections = []
    def choose(chooser):
        def accept():
            chooser.check_visible(False)
            chooser.search.setText("room")
            chooser.check_visible(True)
            selections.append(chooser.keys())
            chooser.confirm.click()
        QTimer.singleShot(0, accept)
        return QDialog.exec(chooser)
    monkeypatch.setattr(ExportScopeDialog, "exec", choose)
    def wait():
        deadline = time.monotonic() + 15
        while panel.busy and time.monotonic() < deadline:
            qt_application.processEvents()
            time.sleep(.01)
        assert not panel.busy
    try:
        window.show()
        window._open_wechat_setup()
        assert panel.wuuud_button.isVisible() and not panel.token.isVisible() and not panel.update_export_button.isEnabled()
        panel.input_tabs.setCurrentIndex(1)
        assert panel.token.isVisible() and panel.sync_button.isVisible()
        panel.token.setText("synthetic-test-token")
        panel.input_tabs.setCurrentIndex(0)
        panel.wuuud_button.click()
        wait()
        assert "5 条消息" in panel.status.text() and panel.update_export_button.isEnabled()
        assert selections == ([[WuuudReader(root).catalog()[0][0]]] if multiple else [])
        write_export(root, {**conversations, "new": [message(32)]})
        panel.update_export_button.click()
        wait()
        assert "复用 1 个会话" in panel.offline_notes.text()
        assert [s["messages"] for s in ChatStore(db).sources()] == [5]
        assert captured == [("", "", "wuuud_catalog"), ("", "", "wuuud"), ("", "", "wuuud")]
        panel.attachment_types.setCurrentIndex(panel.attachment_types.findData("documents"))
        assert panel.attachment_table.rowCount() == 1
        opened = []
        monkeypatch.setattr(window, "perform_file_action", lambda path, action: opened.append((path, action)))
        result = search_service(db).search(SearchQuery("老厂房窗口改造", scope="chat_files", evidence="chat"))[0]
        monkeypatch.setattr(window, "selected_result", lambda: result)
        window.open_selected_file()
        wait()
        assert opened == [(str(root / DOC), "open")] and captured[-1] == ("", "", "locate")
    finally:
        window.close()
        qt_application.processEvents()


@pytest.mark.parametrize("setting", ["{", '{"path":"x","scope":null}', '{"path":"x","scope":{"account":"a","keys":[]}}'])
def test_broken_saved_selection_cannot_update_all(db, setting):
    db.set_setting("wuuud_last_export", setting)
    assert last_export(db) == ("", None)

import os
from pathlib import Path
from threading import Event

import pymupdf
import pytest

from localmind.chats import ChatStore
from localmind.db import LocalMindDB
from localmind.indexer import IndexingService
from localmind.models import OcrResult, SearchQuery
from localmind.ocr import OcrService
from localmind.offline_import import last_export, remember_export
from localmind.parsers import DocumentParser
from localmind.semantic_maintenance import update_wechat_semantics
from localmind.weflow import session_source_key
from localmind.weflow_batch import load_batch
from localmind.wuuud_export import WuuudReader
from test_performance_v02 import CountingEmbedding
from test_weflow_batch import batch_client, run as run_batch
from test_wuuud_offline import DOC, message, rows, run, search_service, write_export


@pytest.fixture
def db(tmp_path):
    db = LocalMindDB(tmp_path / "isolated.db")
    yield db
    db.close()


def scope_for(root):
    reader = WuuudReader(root)
    return {"account": reader.account_key, "keys": list(reader.entries)}


def test_semantics_rejects_replaced_export_even_if_local_scan_indexes_it(db, tmp_path):
    root = write_export(tmp_path / "export")
    run(db, root)
    path = root / DOC
    original = db.get_file_by_path(str(path))["file_hash"]
    path.write_text("蓝铜矿标本批次", encoding="utf-8")
    ocr = OcrService(enabled=False)
    report = update_wechat_semantics(db, embedding_service=CountingEmbedding(), ocr_service=ocr)
    assert report["issues"] and not report["file_summary"]["files_indexed"]
    assert report["file_summary"]["unverified_paths"] == [str(path)]
    assert db.get_file_by_path(str(path))["file_hash"] == original
    query = lambda scope: SearchQuery("蓝铜矿标本批次", scope=scope,
        evidence="content" if scope=="chat_files" else "all", infer_dates=False)
    assert not search_service(db).search(query("chat_files"))
    IndexingService(db, ocr_service=ocr).scan_and_index([path.parent], include_embeddings=False)
    assert search_service(db).search(query("files"))[0].path == str(path)
    assert not search_service(db).search(query("chat_files"))
    assert ChatStore(db).attachments(media_filter="documents")[0]["file_id"] is None


def test_removal_keeps_shared_file_and_shrinks_saved_selection(db, tmp_path):
    private = "media/files/private.txt"
    row = message(7, "file", title="专用.txt", offlineMedia=[{"kind":"file", "path":private}])
    root = write_export(tmp_path / "export", {"a":[rows()[0],row], "b":[rows()[0]]},
                        files={DOC:b"shared body", private:b"private body"})
    scope = scope_for(root)
    run(db, root, scope=scope)
    remember_export(db, str(root), scope)
    store = ChatStore(db)
    source = lambda name: next(s["id"] for s in store.sources() if s["source_key"]==WuuudReader(root).key(name))
    store.remove_source(source("a"))
    assert db.get_file_by_path(str(root/private)) is None and (root/private).is_file()
    assert db.get_file_by_path(str(root/DOC)) is not None
    assert not db.conn.execute("SELECT 1 FROM chunk_fts WHERE chunk_fts MATCH 'private'").fetchone()
    saved, wanted = last_export(db)
    assert wanted["keys"] == scope["keys"][1:]
    assert run(db,saved,scope=wanted)["conversations"] == 1 and len(store.sources()) == 1
    store.remove_source(source("b"))
    assert db.get_file_by_path(str(root/DOC)) is None and last_export(db) == ("",None)
    assert not db.conn.execute("PRAGMA foreign_key_check").fetchall()


@pytest.mark.parametrize("local", ["before", "after", "watched"])
def test_removal_keeps_independent_local_file(db,tmp_path,local):
    root = write_export(tmp_path/"export")
    path = root/DOC
    service = IndexingService(db,ocr_service=OcrService(enabled=False))
    if local == "before":
        service.index_path(path, include_embeddings=False)
    run(db,root)
    if local == "after":
        service.scan_and_index([path.parent],include_embeddings=False)
    if local == "watched":
        db.add_watched_folder(str(path.parent))
    store = ChatStore(db)
    store.remove_source(store.sources()[0]["id"])
    assert db.get_file_by_path(str(path))


def test_legacy_scope_and_file_ownership_migrate_without_opening_export(tmp_path):
    root = write_export(tmp_path/"export")
    path = tmp_path/"old.db"
    db = LocalMindDB(path)
    try:
        scope = scope_for(root)
        run(db,root,scope=scope)
        remember_export(db,str(root),scope)
        with db.conn:
            db.conn.execute("DELETE FROM settings WHERE key='chat_body_ownership_v1'")
            db.conn.execute("DROP TRIGGER chat_body_insert")
            db.conn.execute("DROP TRIGGER chat_body_link")
            db.conn.execute("DROP TABLE chat_body_owners")
            db.conn.execute("ALTER TABLE offline_import_state DROP COLUMN scope_key")
            db.conn.execute("UPDATE files SET scan_status='scanned' WHERE scan_status='attachment'")
    finally:
        db.close()
    db = LocalMindDB(path)
    try:
        store = ChatStore(db)
        store.remove_source(store.sources()[0]["id"])
        assert not db.get_file_by_path(str(root/DOC))
        assert last_export(db) == ("",None) and (root/DOC).is_file()
    finally:
        db.close()


def test_remove_does_not_invalidate_unrelated_alpha_batch(db,tmp_path):
    alpha = batch_client()
    pause = Event()
    def on_update(event):
        if event.get("row",{}).get("status") == "done":
            pause.set()
    run_batch(db, alpha, on_update=on_update, should_cancel=pause.is_set)
    saved = load_batch(db,alpha)
    assert saved["state"] == "paused"
    other = batch_client()
    other.base_url = "http://127.0.0.1:5103"
    run_batch(db,other)
    store = ChatStore(db)
    key = session_source_key(other.base_url, "test-owner", "chat-0")
    other_source = next(s["id"] for s in store.sources() if s["source_key"] == key)
    store.remove_source(other_source)
    assert load_batch(db,other) is None and load_batch(db,alpha)==saved
    run(db,write_export(tmp_path/"export"))
    store.remove_source(next(s["id"] for s in store.sources() if s["kind"]=="wuuud_export"))
    assert load_batch(db,alpha)==saved and run_batch(db,alpha)["resumed"]


def test_noop_reimport_has_no_visible_revision(db,tmp_path):
    root = write_export(tmp_path/"export")
    run(db,root)
    before = db.index_revisions()
    r = run(db,root)
    assert not r["changed"] and r["updated_units"]==0
    assert db.index_revisions()==before
    path = root / DOC
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    touched = run(db, root)
    assert touched["changed"] and touched["updated_units"] == 0
    assert db.index_revisions()[0] > before[0] and db.index_revisions()[1] == before[1]


def test_removal_relinks_shared_body_to_conversation_imported_without_documents(db, tmp_path):
    root = write_export(tmp_path / "export", {"a": [rows()[0]], "b": [rows()[0]]})
    reader = WuuudReader(root)
    a, b = scope_for(root)["keys"]
    run(db, root, scope={"account": reader.account_key, "keys": [b]}, documents=False)
    run(db, root, scope={"account": reader.account_key, "keys": [a]})
    store = ChatStore(db)
    store.remove_source(next(r["id"] for r in store.sources() if r["source_key"] == reader.key("a")))
    physical = db.get_file_by_path(str(root / DOC))
    assert physical and db.conn.execute("SELECT file_id FROM chat_attachments").fetchone()[0] == physical["id"]
    store.remove_source(store.sources()[0]["id"])
    assert db.get_file_by_path(str(root / DOC)) is None


@pytest.mark.parametrize("local", [False, True])
def test_upgrade_detaches_already_corrupted_body_and_preserves_local_scans(tmp_path, local):
    root = write_export(tmp_path / "export")
    path = root / DOC
    db = LocalMindDB(tmp_path / "old.db")
    try:
        run(db, root)
        if local:
            db.add_watched_folder(str(path.parent))
        with db.conn:
            db.conn.execute("DROP TRIGGER chat_unlink_changed_export")
            db.conn.execute("DELETE FROM settings WHERE key='chat_body_ownership_v1'")
            db.conn.execute("UPDATE files SET file_hash='replaced',scan_status='scanned' WHERE path=?", (str(path),))
    finally:
        db.close()
    db = LocalMindDB(tmp_path / "old.db")
    try:
        assert db.conn.execute("SELECT file_id FROM chat_attachments").fetchone()[0] is None
        assert bool(db.get_file_by_path(str(path))) == local and path.is_file()
        assert not db.conn.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        db.close()


def mixed_pdf(path, pages=2):
    with pymupdf.open() as image:
        page = image.new_page(width=200,height=80)
        page.insert_text((15,35),"SAMPLE BATCH 128",fontsize=14)
        bitmap = page.get_pixmap().tobytes("png")
    with pymupdf.open() as doc:
        doc.new_page().insert_text((40,80),"Digital cover sheet with more than thirty native characters.")
        for i in range(pages-1):
            p = doc.new_page(width=200,height=100)
            p.insert_image(pymupdf.Rect(0,0,200,80),stream=bitmap)
            p.insert_text((5,95),str(i+2))
        doc.new_page()
        doc.save(path)


class PageOCR(OcrService):
    def __init__(self):
        super().__init__(enabled=True)
        self._engine = object()
        self.pages = []

    def ocr_image(self, path, *, page_no=None):
        assert Path(path).stat().st_size > 100
        self.pages.append(page_no)
        return OcrResult("蓝铜矿标本批次", "done", page_no=page_no, confidence=.97)


def test_page_ocr_keeps_native_text_and_repairs_old_complete_pdf(tmp_path):
    path = tmp_path/"mixed.pdf"
    mixed_pdf(path)
    db = LocalMindDB(tmp_path/"old.db")
    try:
        service = IndexingService(db,ocr_service=OcrService(enabled=False))
        service.index_path(path,include_embeddings=False)
        assert db.get_file_by_path(str(path))["ocr_status"]=="disabled"
        with db.conn:
            db.conn.execute("UPDATE files SET ocr_status='not_required'")
            db.conn.execute("DELETE FROM settings WHERE key='pdf_page_ocr_v1'")
    finally:
        db.close()
    db = LocalMindDB(tmp_path/"old.db")
    try:
        ocr = PageOCR()
        service = IndexingService(db,ocr_service=ocr)
        assert service.index_path(path,include_embeddings=False)
        assert not service.index_path(path,include_embeddings=False)
        assert ocr.pages == [2] and db.get_file_by_path(str(path))["ocr_status"]=="done"
        parts = [(r["source_type"],r["page_no"]) for r in db.conn.execute("SELECT * FROM chunks ORDER BY id")]
        assert parts == [("pdf",1),("pdf",2),("ocr_pdf",2)]
        assert search_service(db).search(SearchQuery("蓝铜矿标本批次",scope="files"))[0].path == str(path)
    finally:
        db.close()


def test_pdf_ocr_budget_counts_only_pages_that_need_it(tmp_path):
    path = tmp_path/"mixed.pdf"
    mixed_pdf(path,pages=4)
    ocr = PageOCR()
    chunks,parsed,status = DocumentParser(ocr_service=ocr,pdf_ocr_page_limit=2).parse(path)
    assert ocr.pages == [2,3] and (parsed,status)==("parsed","page_limit")
    assert any(c.page_no==4 and c.source_type=="pdf" for c in chunks)


def test_partial_ocr_retry_does_not_discard_a_previously_recognized_page(db, tmp_path):
    class IntermittentOCR(PageOCR):
        failing_page = 3

        def ocr_image(self, path, *, page_no=None):
            if page_no == self.failing_page:
                return OcrResult("", "failed", page_no=page_no)
            return super().ocr_image(path, page_no=page_no)

    path = tmp_path / "retry.pdf"
    mixed_pdf(path, pages=3)
    ocr = IntermittentOCR()
    service = IndexingService(db, ocr_service=ocr)
    service.index_path(path, include_embeddings=False)
    ocr.failing_page = 2
    service.index_path(path, include_embeddings=False)
    assert db.get_file_by_path(str(path))["ocr_status"] == "partial"
    assert [row[0] for row in db.conn.execute(
        "SELECT page_no FROM chunks WHERE source_type='ocr_pdf' ORDER BY page_no")] == [2, 3]

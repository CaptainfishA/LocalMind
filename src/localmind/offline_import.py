"""Import verified offline conversations and then index their local attachment copies."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from itertools import batched
from pathlib import Path

from .chat_indexing import index_attachments
from .chats import ChatStore, digest
from .config import IMAGE_EXTENSIONS, MAX_FILE_SIZE_BYTES, SUPPORTED_EXTENSIONS
from .ocr import OcrService
from .wechat_files import AttachmentLocator
from .weflow import SyncCancelled
from .wuuud_export import KIND, WuuudReader


def last_export(db):
    value = db.get_setting("wuuud_last_export", "")
    if not value.startswith("{"):
        return value, None  # Earlier releases remembered only the directory.
    try:
        data = json.loads(value)
        scope, path = data["scope"], data["path"]
        if (isinstance(path, str) and isinstance(scope["account"], str)
                and isinstance(scope["keys"], list) and scope["keys"] and all(isinstance(k, str) for k in scope["keys"])):
            return path, scope
    except (ValueError, KeyError, TypeError):
        pass
    return "", None  # A damaged saved selection must never become an unrestricted update.


def remember_export(db, path, scope):
    db.set_setting("wuuud_last_export", json.dumps({"path": path, "scope": scope}, ensure_ascii=False))


def forget_export_source(db, account, scope_key):
    """Runs in the removal transaction. An unidentifiable legacy range needs a fresh selection."""
    path, scope = last_export(db)
    if not path or scope and scope["account"] != digest(account):
        return
    if scope and scope_key:
        keys = [key for key in scope["keys"] if key != scope_key]
        if keys:
            if len(keys) != len(scope["keys"]):
                data = {"path": path, "scope": {**scope, "keys": keys}}
                db.conn.execute("UPDATE settings SET value=? WHERE key='wuuud_last_export'",
                                (json.dumps(data, ensure_ascii=False),))
            return
    db.conn.execute("DELETE FROM settings WHERE key='wuuud_last_export'")


def _fingerprint(reader, conv):
    h = hashlib.sha256()
    # Version normalization separately from the producer's schema.
    h.update(json.dumps([2, str(reader.root), conv.checksum]).encode())
    for msg in conv.messages:
        for att in msg.attachments:
            h.update(json.dumps([att.path, att.sha256, att.size, att.md5]).encode())
    return h.hexdigest()


def _locations(db, source_id, conv, changed, cancel):
    attachments = {(m.external_id, n): a for m in conv.messages for n, a in enumerate(m.attachments)}
    refs = []
    for row in db.conn.execute("""SELECT a.*,m.external_id,l.origin AS location_origin,f.path AS indexed_path FROM chat_attachments a
            JOIN chat_messages m ON m.id=a.message_id LEFT JOIN chat_attachment_locations l ON l.attachment_id=a.id
            LEFT JOIN files f ON f.id=a.file_id
            WHERE m.source_id=?""", (source_id,)):
        if cancel():
            raise SyncCancelled("离线导入已暂停")
        att = attachments.get((row["external_id"], row["ordinal"]))
        if not att:
            continue  # A narrower export does not remove existing history.
        if att.path:
            refs.append((row["id"], att))
            if changed:
                if row["indexed_path"] and row["indexed_path"] != att.path and row["link_state"] != "manual":
                    # A relocated export must not keep the old same-hash file as its search target.
                    db.conn.execute("UPDATE chat_attachments SET file_id=NULL,linked_hash=NULL,link_state='missing' WHERE id=?",
                                    (row["id"],))
                db.conn.execute("""INSERT INTO chat_attachment_locations VALUES(?,?,?,?,?)
                    ON CONFLICT(attachment_id) DO UPDATE SET signature=excluded.signature,path=excluded.path,
                    sha256=excluded.sha256,origin=excluded.origin WHERE origin!='manual' OR signature!=excluded.signature""",
                    (row["id"], AttachmentLocator.signature(row), att.path, att.sha256, KIND))
        elif changed and row["location_origin"] == KIND:
            db.conn.execute("DELETE FROM chat_attachment_locations WHERE attachment_id=?", (row["id"],))
            db.conn.execute("UPDATE chat_attachments SET file_id=NULL,linked_hash=NULL,link_state='missing' WHERE id=?",
                            (row["id"],))
    return refs


def import_wuuud(db, selected, *, cache_dir, documents=True, images=False, ocr_service=None,
                 scope=None, should_cancel=lambda: False, progress=lambda _: None):
    """Keyword-first. A checkpoint never skips an outstanding document or OCR request."""
    reader = WuuudReader(selected, cancel=should_cancel)
    store = ChatStore(db)
    before = db.index_revisions()
    report = dict(conversations=0, reused_conversations=0, received=0, updated_units=0, reused_units=0, ocr_pending=0,
                  located=0, unavailable=0, partial_forwards=0, invalid_messages=0, oversized=0,
                  unique_files=0, ready=0, empty=0, empty_conversations=0, content_issues=0, ocr_limited=0,
                  errors=[], cancelled=False, changed=False)
    docs, oversized, unsupported, unique = {}, set(), set(), set()
    media_issues = Counter()
    source_keys = set()
    selection = reader.selected(scope)
    total = len(selection)
    for number, (scope_key, desc) in enumerate(selection, 1):
        try:
            progress(f"校验导出会话 {number}/{total}")
            conv = reader.read(desc)
            key = reader.key(conv.username)
            if key in source_keys:
                raise ValueError("清单内会话身份重复")
            source_keys.add(key)
            report["invalid_messages"] += conv.invalid_messages
            media_issues.update(conv.media_issues)
            report["partial_forwards"] += conv.partial_forwards
            if not conv.messages:
                if conv.invalid_messages:
                    raise ValueError("没有可识别的消息")
                report["empty_conversations"] += 1
                continue
            fingerprint = _fingerprint(reader, conv)
            last = db.conn.execute("""SELECT s.id,i.fingerprint,i.units,i.scope_key FROM chat_sources s
                LEFT JOIN offline_import_state i ON i.source_id=s.id WHERE s.source_key=?""", (key,)).fetchone()
            changed = not last or last["fingerprint"] != fingerprint
            if changed:
                progress(f"建立聊天索引 {number}/{total} · {len(conv.messages)} 条消息")
                with db.index_transaction():
                    result = store.ingest(platform="wechat", account=reader.account, conversation=conv.name, source_key=key,
                                          messages=conv.messages, kind=KIND, should_cancel=should_cancel)
                    source_id = result["source_id"]
                    refs = _locations(db, source_id, conv, True, should_cancel)
                    store.resolve_links(source_id)
                    if should_cancel():
                        raise SyncCancelled("离线导入已暂停")
                    db.conn.execute("""INSERT INTO offline_import_state(source_id,fingerprint,units,scope_key)
                        VALUES(?,?,?,?) ON CONFLICT(source_id) DO UPDATE SET fingerprint=excluded.fingerprint,
                        units=excluded.units,scope_key=excluded.scope_key""",
                        (source_id, fingerprint, result["updated_units"] + result["reused_units"], scope_key))
                report["updated_units"] += result["updated_units"]
                report["reused_units"] += result["reused_units"]
            else:
                if last["scope_key"] != scope_key:
                    with db.index_transaction():
                        db.conn.execute("UPDATE offline_import_state SET scope_key=? WHERE source_id=?", (scope_key, last["id"]))
                refs = _locations(db, last["id"], conv, False, should_cancel)
                report["reused_units"] += last["units"]
                report["reused_conversations"] += 1
            report["conversations"] += 1
            report["received"] += len(conv.messages)
            report["located"] += len(refs)
            for aid, att in refs:
                unique.add(att.path)
                suffix = Path(att.path).suffix.lower()
                if att.size > MAX_FILE_SIZE_BYTES:
                    oversized.add(att.path)
                elif suffix not in SUPPORTED_EXTENSIONS:
                    unsupported.add(att.path)
                elif (images if suffix in IMAGE_EXTENSIONS else documents):
                    docs.setdefault(att.path, []).append(aid)
        except (ValueError, OSError, RuntimeError) as exc:
            if should_cancel() or isinstance(exc, SyncCancelled):
                report["cancelled"] = True
                break
            report["errors"].append(f"会话 {number}：{exc}" if not isinstance(exc, OSError) else f"会话 {number}：文件读取失败")
    report["oversized"], report["unique_files"] = len(oversized), len(unique)
    report.update(unavailable=media_issues.total(), media_issues=dict(media_issues), unsupported=len(unsupported))
    if not report["cancelled"] and docs:
        ocr = ocr_service or OcrService(cache_dir=cache_dir, enabled=images)
        for entries in batched(docs.items(), 128):
            group = [ids for path, ids in entries]
            if should_cancel():
                report["cancelled"] = True
                break
            progress(f"索引导出文件正文 · 共 {len(docs)} 个文件")
            result = index_attachments(db, [ids[0] for ids in group], cache_dir=cache_dir, embedding_service=None,
                                       ocr_service=ocr, include_embeddings=False,
                                       export_paths={ids[0]: path for path, ids in entries},
                                       should_cancel=should_cancel, progress=progress)
            for ids in batched((i for refs in group for i in refs[1:]), 400):
                store.resolve_links(attachment_ids=list(ids))
            report["ready"] += result["ready"]
            report["empty"] += result["empty"]
            report["content_issues"] += result["issues"]
            report["ocr_pending"] += sum(row.get("reason") == "ocr" for row in result["outcomes"])
            report["ocr_limited"] += sum(row.get("reason") == "ocr_limit" for row in result["outcomes"])
            if result["cancelled"]:
                report["cancelled"] = True
                break
    report["changed"] = db.index_revisions() != before
    return report

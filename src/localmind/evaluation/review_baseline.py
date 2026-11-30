"""Replay confirmed questions against frozen excerpts using the desktop keyword search."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from contextlib import closing

from ..chats import CHAT_PREFIX
from ..db import LocalMindDB
from ..models import FileRecord, SearchQuery, TextChunk
from ..reranker import RerankerService
from ..searcher import SearchService
from .review import ReviewStore


def _mount(db, documents):
    """Keep the recorded message/attachment relationships, without reading the named files."""
    targets = {}
    messages = {s["message_id"]: s for d in documents for s in d["sources"]}
    for doc in sorted(documents, key=lambda d: d["source_file_id"]):
        name, ext, stamp = doc["name"], doc["ext"], doc["modified_at"]
        sha = doc.get("indexed_hash") or ""
        record = FileRecord("localmind-review://" + doc["file_id"], name, ext, 0, stamp, stamp, sha)
        body = [TextChunk(c["text"], c["source_type"], c.get("page_no"), c.get("sheet_name")) for c in doc["body"]]
        fid, _ = db.replace_file_index(record, body, parse_status=doc["parse_status"], ocr_status="not_required")
        targets[fid] = doc["file_id"]
        refs = {r["attachment_id"]: r for r in doc["sources"]}
        groups = defaultdict(list)
        for chunk in doc.get("chat_chunks", []):
            groups[chunk["attachment_id"]].append(chunk)
        for aid in sorted(refs.keys() | groups.keys()):
            ref = refs.get(aid, {})
            parts = sorted(groups[aid], key=lambda c: c["id"])
            mid = ref["message_id"] if ref else parts[0]["message_id"]
            meta = messages.get(mid, {})
            # Chat excerpts and their metadata have independent snapshot limits.
            # Missing metadata must not borrow another message's conversation or author.
            sid = meta.get("source_id", -mid)
            conversation = meta.get("conversation", "")
            db.conn.execute("""INSERT OR IGNORE INTO chat_sources(id,source_key,platform,account,conversation,kind,updated_at)
                VALUES(?,?,'wechat','',?,'review','')""", (sid, str(sid), conversation))
            db.conn.execute("""INSERT OR IGNORE INTO chat_messages(id,source_id,external_id,sender,sent_at,body,observed_at)
                VALUES(?,?,?,?,?,?,'')""", (mid, sid, str(mid), meta.get("sender", ""), meta.get("sent_at"), meta.get("body", "")))
            db.conn.execute("""INSERT INTO chat_attachments(id,message_id,ordinal,name,path_hint,sha256,kind,file_id,
                link_state,linked_hash,context,origin) VALUES(?,?,?,?,'',?,'explicit',?,'path',?,?,?)""",
                (aid, mid, aid, name, sha, fid, sha, ref.get("context", ""), ref.get("origin", "")))
            if parts:
                virtual = FileRecord(f"{CHAT_PREFIX}review/{aid}", name, ext, 0, "", meta.get("sent_at") or "", "", scan_status="chat")
                owner, ids = db.replace_file_index(virtual, [TextChunk(c["text"], "chat") for c in parts],
                                                   parse_status="parsed", ocr_status="not_required")
                db.conn.executemany("UPDATE chunk_fts SET file_path=? WHERE rowid=?", ((conversation, i) for i in ids))
                db.conn.executemany("INSERT INTO chat_units VALUES(?,?,?,?,?,'')",
                                    ((i, owner, mid, aid, str(i)) for i in ids))
    db.conn.commit()
    return targets


def evaluate(store):
    questions = store.state["questions"]
    confirmed = [q for q in questions if q["status"] == "confirmed"]
    ranks = []
    no_answer = no_answer_with_hits = 0
    with closing(LocalMindDB(":memory:")) as db:
        if confirmed:
            ids = _mount(db, list(store.documents.values()))
            service = SearchService(db, retrieval_mode="keyword", reranker_service=RerankerService(enabled=False))
            for q in confirmed:
                hits = service.search(SearchQuery(q["text"], scope="chat_files", evidence=q["evidence"],
                                                  infer_dates=False, limit=5))
                if q["outcome"] == "no_complete_answer":
                    no_answer += 1
                    no_answer_with_hits += bool(hits)
                    continue
                positives = {fid for fid, grade in q["judgments"].items() if grade >= 2}
                ranks.append(next((n for n, h in enumerate(hits, 1) if ids[h.file_id] in positives), None))
    return {"mode": "keyword", "scope": "frozen_excerpts", "candidates": len(store.documents),
            "confirmed": len(confirmed), "excluded": len(questions) - len(confirmed),
            "answerable": len(ranks), "first_judged_positive_ranks_at_5": ranks,
            "known_positive_hits_at_5": sum(r is not None for r in ranks),
            "no_complete_answer": no_answer, "no_complete_answer_with_results": no_answer_with_hits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    print(json.dumps(evaluate(ReviewStore(parser.parse_args().directory)), indent=2))

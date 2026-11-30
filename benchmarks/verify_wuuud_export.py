"""Exercise selected conversations of a real export without keeping its data or queries."""
import argparse
import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

from localmind.chat_timeline import discussions, window
from localmind.db import LocalMindDB
from localmind.models import SearchQuery
from localmind.offline_import import import_wuuud
from localmind.reranker import RerankerService
from localmind.searcher import SearchService
from localmind.wechat_files import AttachmentLocator
from localmind.wuuud_export import WuuudReader


def probes(db, cache):
    search = SearchService(db, retrieval_mode="keyword", reranker_service=RerankerService(enabled=False))
    locator = AttachmentLocator(db, cache_dir=cache)
    query_text = re.compile(r"[\u4e00-\u9fff]{6,12}")

    def ranks(rows, evidence):
        tried, ranks, timelines = set(), [], 0
        for target, path, content in rows:
            phrase = query_text.search(content or "")
            if path in tried or not phrase:
                continue
            tried.add(path)
            hits = search.search(SearchQuery(phrase[0], scope="chat_files", evidence=evidence, infer_dates=False, limit=5))
            match = next(((i, h) for i, h in enumerate(hits, 1) if h.path == path or target is not None and h.attachment_id == target), None)
            ranks.append(match[0] if match else None)
            if match and evidence == "chat" and match[1].chat_source:
                groups, _ = discussions(db.db_path, match[1])
                timelines += int(bool(groups and window(db.db_path, match[1], groups[0]).rows))
            if len(ranks) == 5:
                break
        return ranks, timelines

    content, _ = ranks(db.conn.execute("""SELECT NULL,f.path,c.chunk_text FROM files f JOIN chunks c ON c.file_id=f.id
        WHERE f.scan_status!='chat' AND EXISTS (SELECT 1 FROM chat_attachments a WHERE a.file_id=f.id)
        ORDER BY c.id"""), "content")
    replies, timelines = ranks(db.conn.execute("""SELECT a.id,l.path,coalesce(r.display_body,r.body)
        FROM chat_attachments a JOIN chat_attachment_locations l ON l.attachment_id=a.id
        JOIN chat_messages m ON m.id=a.message_id JOIN chat_messages r ON r.source_id=m.source_id AND r.reply_to=m.external_id
        WHERE m.message_type='file' AND r.message_type IN ('text','quote') ORDER BY r.id"""), "chat")
    located = {}
    for kind in ("image", "file"):
        row = db.conn.execute("""SELECT a.id,l.path FROM chat_attachments a JOIN chat_attachment_locations l ON l.attachment_id=a.id
            JOIN chat_messages m ON m.id=a.message_id WHERE m.message_type=? ORDER BY a.size DESC LIMIT 1""", (kind,)).fetchone()
        if row:
            located[kind] = locator.locate(row["id"])["path"] == row["path"]
    return dict(body_top5=content, reply_top5=replies, timelines=timelines, open_preflight=located)


def verify(selected, rows):
    reader = WuuudReader(selected)
    catalog = reader.catalog()
    if any(i < 1 or i > len(catalog) for i in rows) or len(set(rows)) != len(rows):
        raise ValueError("请选择清单内互不重复的会话序号（从 1 开始）")
    sample = [catalog[i-1] for i in rows]
    expected = sorted(count for _, _, count, _ in sample if count)
    known = {reader.key(meta["username"]): count for key, _, count, _ in sample
             if (meta := reader.entries[key].get("meta")) and meta.get("username")}
    with tempfile.TemporaryDirectory(prefix="localmind-wuuud-qa-") as tmp:
        db = LocalMindDB(Path(tmp) / "sample.db")
        try:
            def ingest(entries):
                start = perf_counter()
                result = import_wuuud(db, selected, cache_dir=tmp,
                                      scope={"account": reader.account_key, "keys": [row[0] for row in entries]})
                # Export names, paths, queries and message text never enter the report.
                return {**result, "errors": len(result["errors"]), "seconds": round(perf_counter()-start, 2)}

            first = ingest(sample)
            counts = lambda: [db.conn.execute("SELECT COUNT(*) FROM " + t).fetchone()[0]
                              for t in ("chat_sources", "chat_messages", "chat_attachments", "chunks")]
            before = counts()
            revision = db.index_revisions()
            repeat = ingest(sample)
            actual = dict(db.conn.execute("""SELECT s.source_key,COUNT(m.id) FROM chat_sources s
                LEFT JOIN chat_messages m ON m.source_id=s.id GROUP BY s.id"""))
            coverage = dict(quotes_linked=db.conn.execute("""SELECT COUNT(*) FROM chat_messages r JOIN chat_messages m
                ON m.source_id=r.source_id AND m.external_id=r.reply_to""").fetchone()[0],
                            types=dict(Counter(r[0] for r in db.conn.execute(
                                "SELECT message_type FROM chat_messages") if r[0] in {"file","image","quote","chatHistory","text"})))
            report = dict(catalog=len(catalog), sampled=len(sample), expected_messages=sum(expected),
                          per_conversation_counts_match=sorted(actual.values()) == expected and
                          all(actual.get(k, 0) == n for k, n in known.items()), verified_identities=len(known),
                          stable_rows=counts() == before, stable_revisions=db.index_revisions() == revision,
                          first=first, repeat=repeat, **coverage, **probes(db, tmp))
            return report
        finally:
            db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rows", nargs="+", type=int, required=True, help="1-based manifest ordinals")
    args = parser.parse_args()
    report = verify(args.directory, args.rows)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    raise SystemExit(0 if report["per_conversation_counts_match"] and report["stable_rows"] and report["stable_revisions"]
                     and not any(report[phase]["errors"] or report[phase]["cancelled"] for phase in ("first", "repeat"))
                     and not report["repeat"]["updated_units"] and not report["repeat"]["changed"]
                     and all(report["open_preflight"].values()) else 1)

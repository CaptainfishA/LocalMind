"""Measure desktop-worker latency in fresh processes, using synthetic files and a cached CPU model."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def measure(db, cache, mode, preheat):
    from localmind.models import SearchQuery
    from localmind.ui import SearchWorker
    worker = SearchWorker(str(db), str(cache), "cpu", "cpu")
    worker.embedding_service.local_files_only = True
    timings, errors, hits = [], [], []
    def finished(results, diagnostics, timing):
        timings.append(round(timing["total_ms"], 1))
        hits.append(len(results))
    worker.finished.connect(finished)
    worker.failed.connect(errors.append)
    try:
        start = perf_counter()
        if preheat:
            worker.warm(mode)
        prep = (perf_counter() - start) * 1000
        for query in ("尾款支付时间", "供应商验收安排"):
            worker.process(dict(query=SearchQuery(query), enable_reranker=False, retrieval_mode=mode))
        assert not errors and len(hits) == 2 and all(hits), (errors, hits)
        print(f"{mode:8} preheat={int(preheat)} prep_ms={prep:.1f} query_ms={timings}", flush=True)
    finally:
        worker.close()


def main():
    from localmind.config import default_model_cache_dir
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=default_model_cache_dir())
    parser.add_argument("--sample-db", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("keyword", "hybrid"))
    parser.add_argument("--preheat", action="store_true")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.sample_db:
        measure(args.sample_db, args.cache, args.mode, args.preheat)
        return
    from localmind.db import LocalMindDB
    from localmind.embeddings import EmbeddingService
    from localmind.indexer import IndexingService
    from localmind.ocr import OcrService
    with TemporaryDirectory() as temp:
        root = Path(temp)
        files = root / "files"
        files.mkdir()
        for i in range(64):
            (files / f"{i:03}.txt").write_text(f"采购计划 {i}：供应商验收安排，尾款支付时间为次月。", encoding="utf8")
        path = root / "sample.db"
        db = LocalMindDB(path)
        embed = EmbeddingService(cache_dir=args.cache, device="cpu", local_files_only=True)
        if embed.active_model_name != embed.model_name:
            raise SystemExit("The BGE model must already be cached; no download is performed.")
        IndexingService(db, embedding_service=embed, ocr_service=OcrService(enabled=False)).scan_and_index([files])
        db.close()
        for mode in ("keyword", "hybrid"):
            for preheat in (False, True):
                subprocess.run([sys.executable, "-B", "-X", "utf8", __file__, "--cache", str(args.cache),
                                "--sample-db", str(path), "--mode", mode, *(["--preheat"] if preheat else [])],
                               check=True)


if __name__ == "__main__":
    main()

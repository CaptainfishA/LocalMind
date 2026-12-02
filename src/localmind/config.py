from __future__ import annotations

import os
import json
from pathlib import Path

APP_NAME = "LocalMind"
DB_FILENAME = "localmind.db"
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
EMBEDDING_DIM = 512
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_MODELS = {
    RERANKER_MODEL: "BGE v2 M3 · 多语言",
    "BAAI/bge-reranker-base": "BGE Base · 中文与英文",
}
RERANK_TOP_K = 30
QUICK_RERANK_TOP_K = 4
EMBEDDING_BATCH_SIZE = 64
INDEX_FILE_BATCH_SIZE = 32
INDEX_CHUNK_BATCH_SIZE = 256
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024
PDF_OCR_PAGE_LIMIT = 10
# V0.2 no longer truncates a selected folder after an arbitrary number of files.
# The UI still recommends indexing user-selected folders instead of a whole drive.
SCAN_FILE_LIMIT: int | None = None

SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".docx",
    ".xlsx",
    ".pptx",
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
OFFICE_EXTENSIONS = {".docx", ".xlsx", ".pptx"}
TEXT_EXTENSIONS = {".txt", ".md", ".csv"}


def selected_reranker(value: str | None) -> str:
    return value if value in RERANKER_MODELS else RERANKER_MODEL


def default_data_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / APP_NAME
    return Path.home() / ".localmind"


def default_db_path() -> Path:
    pointer = default_data_dir() / "storage.json"
    try:
        config = json.loads(pointer.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default_data_dir() / DB_FILENAME
    except ValueError as exc:
        raise ValueError("索引位置配置损坏，请恢复 storage.json 后重试。") from exc
    location = config.get("database") if isinstance(config, dict) else None
    if not isinstance(location, str) or not Path(location).is_absolute() or Path(location).name != DB_FILENAME:
        raise ValueError("索引位置无效，请检查 storage.json。")
    path = Path(location)
    if not path.is_file():
        # A disconnected disk must not silently become a new, empty library.
        raise FileNotFoundError(f"找不到原索引，请接回磁盘或恢复文件：{path}")
    return path


def default_model_cache_dir() -> Path:
    return default_data_dir() / "models"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from .config import default_model_cache_dir

CACHE_MARKER = ".localmind-model-cache"
CUSTOM_CACHE_FOLDER = "LocalMindModels"


@dataclass(frozen=True, slots=True)
class CacheStats:
    path: Path
    files: int
    bytes_total: int


def resolve_model_cache_dir(configured: str | Path | None = None) -> Path:
    path = Path(configured).expanduser() if configured else default_model_cache_dir()
    return path.resolve()


def prepare_model_cache_dir(path: str | Path | None = None) -> Path:
    cache_dir = resolve_model_cache_dir(path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / CACHE_MARKER
    # A configured path may already be a shared model store. Reading it does
    # not give LocalMind ownership of the other files that happen to live here.
    if not marker.exists() and not any(cache_dir.iterdir()):
        with marker.open("a", encoding="ascii") as handle:
            if handle.tell() == 0:
                handle.write("LocalMind managed model cache\n")
    return cache_dir


def _protect_library(cache_dir: Path, database: str | Path | None) -> None:
    if database and Path(database).resolve().is_relative_to(cache_dir):
        raise ValueError("索引保存在这里，请选择与索引分开的缓存目录。")


def prepare_custom_cache_dir(parent: str | Path, *, database=None) -> Path:
    selected = Path(parent).expanduser().resolve()
    cache_dir = (
        selected
        if selected.name == CUSTOM_CACHE_FOLDER and (selected / CACHE_MARKER).is_file()
        else selected / CUSTOM_CACHE_FOLDER
    )
    _protect_library(cache_dir.resolve(), database)
    if cache_dir.is_dir() and not (cache_dir / CACHE_MARKER).exists() and any(cache_dir.iterdir()):
        raise ValueError("缓存目录中已有其他文件，请选择空目录。")
    return prepare_model_cache_dir(cache_dir)


def model_cache_stats(path: str | Path | None = None) -> CacheStats:
    cache_dir = resolve_model_cache_dir(path)
    if not cache_dir.exists():
        return CacheStats(path=cache_dir, files=0, bytes_total=0)
    files = 0
    bytes_total = 0
    for item in cache_dir.rglob("*"):
        try:
            if item.is_file() and item.name != CACHE_MARKER:
                files += 1
                bytes_total += item.stat().st_size
        except OSError:
            continue
    return CacheStats(path=cache_dir, files=files, bytes_total=bytes_total)


def clear_model_cache(path: str | Path | None = None, *, database=None) -> CacheStats:
    cache_dir = resolve_model_cache_dir(path)
    _protect_library(cache_dir, database)
    if not cache_dir.exists():
        return CacheStats(cache_dir, 0, 0)
    if not (cache_dir / CACHE_MARKER).is_file():
        raise ValueError("这个目录不是 LocalMind 的专用缓存，不会清理。")
    if cache_dir.parent == cache_dir or cache_dir == Path.home().resolve():
        raise ValueError("拒绝清理过于宽泛的目录")

    before = model_cache_stats(cache_dir)
    for item in cache_dir.iterdir():
        if item.name == CACHE_MARKER:
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    prepare_model_cache_dir(cache_dir)
    return before


def format_bytes(size: int) -> str:
    value = float(max(size, 0))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit in {"B", "KB"} else f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TB"

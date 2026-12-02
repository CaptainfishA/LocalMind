"""Measure cache usage on demand, outside the UI and search threads."""
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot
from PySide6.QtWidgets import QHBoxLayout, QWidget

from ..cache_manager import format_bytes, model_cache_stats
from .widgets import button, label


class _Result(QObject):
    finished = Signal(int, str)


class _Measure(QRunnable):
    def __init__(self, path, generation, result):
        super().__init__()
        self.path, self.generation, self.result = path, generation, result

    def run(self):
        try:
            stats = model_cache_stats(self.path)
            text = f"上次统计：{stats.files:,} 个文件 · {format_bytes(stats.bytes_total)}"
        except OSError:
            text = "无法读取缓存目录"
        self.result.finished.emit(self.generation, text)


class CacheUsage(QWidget):
    def __init__(self):
        super().__init__()
        self.path = None
        self.generation = 0
        self.result = _Result()
        self.result.finished.connect(self._finish)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.measure = button("统计占用", "hard-drive", self.start)
        self.note = label("")
        row.addWidget(self.measure)
        row.addWidget(self.note, 1)

    def reset(self, path):
        self.path = path
        self.generation += 1
        self.measure.setEnabled(True)
        self.note.clear()

    def start(self):
        self.measure.setEnabled(False)
        self.note.setText("正在统计…")
        QThreadPool.globalInstance().start(_Measure(self.path, self.generation, self.result))

    @Slot(int, str)
    def _finish(self, generation, text):
        # Clearing or switching caches invalidates even a still-running measurement of the same path.
        if generation == self.generation:
            self.measure.setEnabled(True)
            self.note.setText(text)

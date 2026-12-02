"""Select a library before opening SQLite. Existing installations keep their original database."""
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QLockFile
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QStackedWidget, QVBoxLayout, QWidget,
)

from ..config import DB_FILENAME, default_data_dir, default_db_path, default_model_cache_dir
from ..cache_manager import CACHE_MARKER
from ..db import LocalMindDB
from ..runtime import detect_runtime_capabilities
from .branding import application_icon, style_caption
from .widgets import button, label


def library_target(directory: str) -> Path:
    folder = Path(directory.strip()).expanduser()
    if not folder.is_absolute() or str(folder).startswith(("//", "\\\\")):
        raise ValueError("请选择本机磁盘上的完整目录。")
    folder = folder.resolve()
    runtime = Path(sys.executable).parent
    managed_cache = any((p / CACHE_MARKER).is_file() for p in (folder, *folder.parents))
    if managed_cache or folder.is_relative_to(default_model_cache_dir().resolve()) or (
        (runtime / "python313._pth").is_file() and folder.is_relative_to(runtime.parent)
    ):
        raise ValueError("请将索引放在程序和模型缓存目录之外，避免卸载或清缓存时误删。")
    if folder.exists() and not folder.is_dir():
        raise ValueError("这里不是文件夹。")
    target = folder / DB_FILENAME
    if target.exists():
        raise ValueError("这里已有同名索引，不会覆盖。请选择其他目录。")
    return target


def create_library(directory, settings):
    target = library_target(directory)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.touch(exist_ok=False)
    db = None
    tmp = None
    try:
        db = LocalMindDB(target)
        with db.conn:
            db.conn.executemany("INSERT OR REPLACE INTO settings(key,value) VALUES(?,?)", settings.items())
        home = default_data_dir()
        home.mkdir(parents=True, exist_ok=True)
        # Publish the location only after the database and its settings are durable.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=home, delete=False) as stream:
            tmp = Path(stream.name)
            json.dump({"database": str(target)}, stream, ensure_ascii=False)
        os.replace(tmp, home / "storage.json")
        return db
    except BaseException:
        if db is not None:
            db.close()
        target.unlink(missing_ok=True)
        raise
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


class SetupDialog(QDialog):
    def __init__(self, capabilities):
        super().__init__()
        self.db = None
        self.setWindowTitle("设置 LocalMind")
        self.setWindowIcon(application_icon())
        self.setMinimumWidth(500)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 24, 30, 24)
        layout.setSpacing(15)
        top = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(application_icon().pixmap(32, 32))
        top.addWidget(logo)
        top.addWidget(label("LocalMind", "brand"))
        top.addStretch()
        self.step = label("1 / 2", "mutedText")
        top.addWidget(self.step)
        layout.addLayout(top)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages)
        first = self.page("索引存在哪里？", "索引里有文件正文和聊天片段。选择自己的本地目录，不建议放在共享盘或云同步目录。")
        first.addWidget(label("索引目录", "sectionTitle"))
        path_row = QHBoxLayout()
        self.directory = QLineEdit(str(default_data_dir()))
        self.directory.setAccessibleName("索引目录")
        path_row.addWidget(self.directory)
        path_row.addWidget(button("浏览", "folder", self.browse))
        first.addLayout(path_row)
        first.addWidget(label(f"索引文件名为 {DB_FILENAME}。原文件留在原处，要搜的文件夹稍后再添加。", "mutedText", wrap=True))
        first.addStretch()
        second = self.page("这台电脑怎么跑模型？", "这些选项以后可以在「本地文件」和「索引与模型」里调整。模型第一次使用时可能需要下载。")
        form = QFormLayout()
        self.device = QComboBox()
        self.device.addItem("自动选择", "auto")
        self.device.addItem("仅 CPU", "cpu")
        self.device.addItem("NVIDIA GPU", "cuda")
        self.device.model().item(2).setEnabled(capabilities.cuda_available)
        form.addRow("语义搜索", self.device)
        second.addLayout(form)
        note = (f"检测到 {capabilities.cuda_name}。自动模式优先用显卡，显存紧张时可选 CPU。"
                if capabilities.cuda_available else "当前运行环境未检测到可用的 CUDA。选 CPU 也能按大意搜索。")
        second.addWidget(label(note, "mutedText", wrap=True))
        self.ocr = QCheckBox("识别图片和扫描 PDF 中的文字")
        self.ocr.setChecked(True)
        self.rerank = QCheckBox("对候选结果再排一次（更慢）")
        self.rank_device = QComboBox()
        for title, key, enabled in (("自动选择", "auto", True), ("CPU", "cpu", True),
                                    ("NVIDIA GPU", "cuda", capabilities.cuda_available),
                                    ("ONNX Runtime", "onnx", capabilities.onnx_available)):
            self.rank_device.addItem(title, key)
            self.rank_device.model().item(self.rank_device.count() - 1).setEnabled(enabled)
        self.rank_device.setAccessibleName("精排设备")
        self.rank_device.hide()
        self.rerank.toggled.connect(self.rank_device.setVisible)
        self.warm = QCheckBox("启动后预热已缓存的搜索模型")
        self.warm.setChecked(True)
        for item in (self.ocr, self.rerank, self.rank_device, self.warm):
            second.addWidget(item)
        second.addStretch()
        actions = QHBoxLayout()
        actions.addWidget(button("退出", "x", self.reject))
        actions.addStretch()
        self.back = button("上一步", "chevron-left", lambda: self.switch(0))
        actions.addWidget(self.back)
        self.next = button("下一步", "chevron-right", self.advance, primary=True)
        actions.addWidget(self.next)
        layout.addLayout(actions)
        self.switch(0)

    def page(self, title, note):
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 8, 0, 10)
        box.setSpacing(12)
        box.addWidget(label(title, "pageTitle"))
        box.addWidget(label(note, "mutedText", wrap=True))
        self.pages.addWidget(page)
        return box

    def switch(self, index):
        self.pages.setCurrentIndex(index)
        self.step.setText(f"{index + 1} / 2")
        self.back.setVisible(bool(index))
        self.next.setText("开始使用" if index else "下一步")

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, "选择索引保存目录", self.directory.text())
        if path:
            self.directory.setText(path)

    def advance(self):
        try:
            if self.pages.currentIndex() == 0:
                library_target(self.directory.text())
                self.switch(1)
                return
            self.db = create_library(self.directory.text(), dict(
                embedding_device=self.device.currentData(), ocr_enabled=str(int(self.ocr.isChecked())),
                reranker_enabled=str(int(self.rerank.isChecked())), reranker_runtime=self.rank_device.currentData(),
                search_warmup=str(int(self.warm.isChecked())),
                privacy_accepted_v02="1"))
        except (ValueError, OSError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "无法建立索引库", str(exc))
            return
        self.accept()


def open_library():
    home = default_data_dir()
    home.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(home / "first-run.lock"))
    if not lock.tryLock(0):
        raise OSError("另一个 LocalMind 窗口正在打开索引库，请稍后再试。")
    try:
        path = default_db_path()
        if path.is_file():
            return LocalMindDB(path)
        dialog = SetupDialog(detect_runtime_capabilities())
        style_caption(dialog)
        return dialog.db if dialog.exec() == QDialog.DialogCode.Accepted else None
    finally:
        lock.unlock()

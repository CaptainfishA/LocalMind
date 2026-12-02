"""The local library: watched folders, indexing preferences and recent scans."""
from datetime import date
from pathlib import Path

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QCheckBox, QFrame, QHBoxLayout, QLayout, QListView, QListWidget, QListWidgetItem, QProgressBar,
    QScrollArea, QStyle, QStyledItemDelegate, QVBoxLayout,
)

from ..ui_formatting import display_time, plain_tooltip
from .widgets import ElidedLabel, button, divider, icon, label, page_layout

PATH = Qt.ItemDataRole.UserRole
META = PATH + 1
FOLDER_HEIGHT = 126
EVENT_HEIGHT = 64
STATES = {
    "done": ("已完成", "check", "#216751", "#e2f2e9"),
    "done_with_errors": ("部分完成", "circle-help", "#86591e", "#fbefd6"),
    "failed": ("失败", "x", "#a54043", "#fbe8e6"),
    "cancelled": ("已取消", "pause", "#626b77", "#edf0f4"),
    "running": ("未结束", "clock", "#466b8e", "#e9f1f8"),
}


def state_style(status):
    return STATES.get(status, ("未知状态", "circle-help", "#626b77", "#edf0f4"))


def short_time(stamp):
    when = display_time(stamp)
    day, _, clock = when.partition(" ")
    return f"今天 {clock}" if day == date.today().isoformat() else when


def draw_line(painter, base_font, rect, value, size, color, *, strong=False, middle=False):
    font = QFont(base_font)
    font.setPixelSize(size)
    font.setWeight(QFont.Weight.DemiBold if strong else QFont.Weight.Normal)
    painter.setFont(font)
    painter.setPen(QColor(color))
    mode = Qt.TextElideMode.ElideMiddle if middle else Qt.TextElideMode.ElideRight
    painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                     painter.fontMetrics().elidedText(value, mode, max(0, rect.width())))


class FolderTile(QStyledItemDelegate):
    def sizeHint(self, option, index):  # noqa: N802
        return self.parent().gridSize()

    def paint(self, painter, option, index):
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = option.rect.adjusted(2, 3, -8, -6)
        selected = option.state & QStyle.StateFlag.State_Selected
        hover = option.state & QStyle.StateFlag.State_MouseOver
        painter.setBrush(QColor("#edf6f1" if selected else "#f5f8f6" if hover else "#fafbf9"))
        painter.setPen(QColor("#348266" if selected else "#a5beb1" if hover else "#d8e2dc"))
        painter.drawRoundedRect(box, 8, 8)
        x, y, width = box.x() + 15, box.y(), box.width() - 30
        tile = QRect(x, y + 12, 31, 31)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#f5e7c7"))
        painter.drawRoundedRect(tile, 6, 6)
        icon("folder", "#916728", 19).paint(painter, tile.adjusted(6, 6, -6, -6))
        draw_line(painter, option.font, QRect(x+41, y+10, width-41, 35), index.data(), 17, "#243d35", strong=True)
        draw_line(painter, option.font, QRect(x, y+48, width, 23), index.data(PATH), 14, "#51665e", middle=True)
        painter.setPen(QColor("#dfe7e1"))
        painter.drawLine(x, y+79, x+width, y+79)
        count, when = index.data(META)
        draw_line(painter, option.font, QRect(x, y+85, width//2, 24), count, 14, "#345849")
        font = QFont(option.font)
        font.setPixelSize(13)
        painter.setFont(font)
        painter.setPen(QColor("#596a64"))
        area = QRect(x+width//2, y+85, width-width//2, 24)
        painter.drawText(area, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                         painter.fontMetrics().elidedText(when, Qt.TextElideMode.ElideRight, area.width()))
        painter.restore()


class FolderList(QListWidget):
    def __init__(self):
        super().__init__()
        self.setAccessibleName("索引文件夹")
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setMovement(QListView.Movement.Static)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setSelectionRectVisible(False)
        self.setDragEnabled(False)
        self.setAcceptDrops(False)
        self.setUniformItemSizes(True)
        self.setMouseTracking(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setItemDelegate(FolderTile(self))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def fit_tiles(self):
        # Reserve scrollbar space before choosing columns so its appearance cannot reflow the grid.
        width = max(1, self.width() - self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent) - 2)
        columns = min(max(1, self.count()), max(1, width // 290), 3)
        size = QSize(width // columns, FOLDER_HEIGHT)
        if self.gridSize() != size:
            self.setGridSize(size)
        self.setFixedHeight(min(2, (self.count() + columns - 1) // columns) * FOLDER_HEIGHT + 2)

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self.fit_tiles()

    def add_path(self, path):
        item = QListWidgetItem(Path(path).name or path)
        item.setData(PATH, path)
        item.setData(META, ("尚未扫描", ""))
        item.setToolTip(plain_tooltip(path))
        item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, path)
        self.addItem(item)

    def paths(self):
        return [self.item(i).data(PATH) for i in range(self.count())]


class ScanEvent(QStyledItemDelegate):
    def paint(self, painter, option, index):
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = option.rect.adjusted(6, 0, -12, 0)
        x, y, w = box.x(), box.y(), box.width()
        status, summary, when = index.data(META)
        state, glyph, ink, tint = state_style(status)
        painter.setPen(QColor("#d6e0db"))
        if index.row():
            painter.drawLine(x+13, y, x+13, y+18)
        if index.row()+1 < index.model().rowCount():
            painter.drawLine(x+13, y+43, x+13, y+EVENT_HEIGHT)
        badge = QRect(x, y+17, 27, 27)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(tint))
        painter.drawEllipse(badge)
        icon(glyph, ink, 16).paint(painter, badge.adjusted(6, 6, -6, -6))
        draw_line(painter, option.font, QRect(x+42, y+5, w-220, 28), index.data(), 16, "#253b33", strong=True)
        draw_line(painter, option.font, QRect(x+42, y+31, w-215, 25), summary, 14, "#50665c")
        font = QFont(option.font)
        font.setPixelSize(14)
        painter.setFont(font)
        align = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        painter.setPen(QColor(ink))
        painter.drawText(QRect(x+w-112, y+5, 112, 28), align, state)
        painter.setPen(QColor("#596a64"))
        painter.drawText(QRect(x+w-162, y+31, 162, 25), align, when)
        painter.restore()


class LibraryScroll(QScrollArea):
    folders_dropped = Signal(list)

    def dragEnterEvent(self, event):  # noqa: N802
        if event.possibleActions() & Qt.DropAction.CopyAction and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.ignore()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, event):  # noqa: N802
        if not event.possibleActions() & Qt.DropAction.CopyAction:
            event.ignore()
            return
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        folders = [path for path in paths if Path(path).is_dir()]
        if folders:
            self.folders_dropped.emit(folders)
            # We record paths only. Never tell Explorer to move the originals.
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()


def build_folder_page(host):
    page, layout = page_layout()
    layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
    layout.setSpacing(10)
    heading = QHBoxLayout()
    heading.addWidget(label("我的文件夹", "libraryTitle"))
    count = label("0", "folderCount")
    heading.addWidget(count)
    remove = button("移除目录", "trash-2", host.remove_folder, compact=True, tip="停止索引所选文件夹，不删除文件")
    heading.addWidget(remove)
    heading.addStretch()
    heading.addWidget(button("添加文件夹", "plus", host.add_folder))
    host.scan_button = button("更新索引", "refresh-cw", host.start_scan, primary=True)
    heading.addWidget(host.scan_button)
    host.cancel_scan_button = button("取消扫描", "x", host.cancel_scan)
    host.cancel_scan_button.setEnabled(False)
    host.cancel_scan_button.hide()
    heading.addWidget(host.cancel_scan_button)
    layout.addLayout(heading)
    folders = host.folder_list = FolderList()
    layout.addWidget(folders)
    empty = label("把文件夹拖到这里，或点击「添加文件夹」。", "emptyFolder", wrap=True)
    empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
    empty.setMinimumHeight(82)
    layout.addWidget(empty)

    def fit(*_):
        n = folders.count()
        count.setText(str(n))
        folders.setVisible(n > 0)
        folders.fit_tiles()
        empty.setVisible(not n)
        host.scan_button.setEnabled(n > 0 and host.scan_thread is None)
        remove.setVisible(bool(folders.selectedItems()))

    folders.model().rowsInserted.connect(fit)
    folders.model().rowsRemoved.connect(fit)
    folders.itemSelectionChanged.connect(fit)
    fit()
    layout.addSpacing(8)
    layout.addWidget(divider())
    lower = QHBoxLayout()
    lower.setSpacing(24)
    layout.addLayout(lower)
    activity = QVBoxLayout()
    activity.setAlignment(Qt.AlignmentFlag.AlignTop)
    activity.setSpacing(7)
    lower.addLayout(activity, 1)
    options = QFrame()
    options.setObjectName("libraryOptions")
    options.setFixedWidth(224)
    lower.addWidget(options, 0, Qt.AlignmentFlag.AlignTop)
    line = QVBoxLayout(options)
    line.setContentsMargins(20, 0, 0, 4)
    line.setSpacing(9)
    line.addWidget(label("索引选项", "libraryTitle"))
    host.enable_ocr = QCheckBox("图片文字")
    host.enable_embedding = QCheckBox("语义索引")
    host.enable_monitor = QCheckBox("实时监控")
    host.startup_scan = QCheckBox("启动时更新")
    for field, key in ((host.enable_ocr, "ocr_enabled"), (host.enable_embedding, "embedding_enabled"),
                       (host.enable_monitor, "monitor_enabled"), (host.startup_scan, "startup_scan")):
        if field in (host.enable_ocr, host.enable_monitor):
            line.addSpacing(3)
            line.addWidget(label("内容识别" if field is host.enable_ocr else "自动更新", "optionsCaption"))
        field.setChecked(host.db.get_setting(key, "1") == "1")
        if key == "monitor_enabled":
            field.toggled.connect(host._monitor_toggled)
        else:
            field.toggled.connect(lambda checked, k=key: host.db.set_setting(k, str(int(checked))))
        line.addWidget(field)
    host.monitor_status = label("等待添加文件夹", "mutedText", wrap=True)
    line.addWidget(host.monitor_status)
    history = QHBoxLayout()
    history.addWidget(label("最近任务", "libraryTitle"), 1)
    detail = host.log_toggle = button("运行明细", "chevron-right", lambda: None)
    detail.setCheckable(True)
    detail.setEnabled(False)
    history.addWidget(detail)
    activity.addLayout(history)
    host.activity_label = ElidedLabel("还没有扫描记录")
    host.activity_label.setObjectName("activityLine")
    activity.addWidget(host.activity_label)
    host.progress_bar = QProgressBar()
    host.progress_bar.setRange(0, 0)
    host.progress_bar.setTextVisible(False)
    host.progress_bar.hide()
    activity.addWidget(host.progress_bar)
    events = host.job_history = QListWidget()
    events.setAccessibleName("最近扫描任务")
    events.setItemDelegate(ScanEvent(events))
    events.setSelectionMode(QListView.SelectionMode.NoSelection)
    events.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    events.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    activity.addWidget(events)
    host.progress_log = host._text_preview("暂无运行明细")
    host.progress_log.document().setMaximumBlockCount(160)
    host.progress_log.setMaximumHeight(108)
    host.progress_log.hide()
    detail.toggled.connect(host.progress_log.setVisible)
    detail.toggled.connect(lambda opened: detail.setIcon(icon("chevron-down" if opened else "chevron-right")))
    activity.addWidget(host.progress_log)
    layout.addStretch(1)
    scroll = LibraryScroll()
    scroll.setAcceptDrops(True)
    scroll.folders_dropped.connect(host.add_folder_paths)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    scroll.setWidgetResizable(True)
    scroll.setWidget(page)
    host.tabs.addWidget(scroll)


def refresh_jobs(host):
    # Read one job per watched folder, not the files inside it. This also works with unplugged disks.
    latest = {row[0]: row for row in host.db.conn.execute("""
        SELECT w.path,j.started_at,j.files_seen,j.status FROM watched_folders w LEFT JOIN scan_jobs j
          ON j.id=(SELECT id FROM scan_jobs WHERE root_path=w.path ORDER BY id DESC LIMIT 1)
        WHERE w.enabled=1""")}
    for i in range(host.folder_list.count()):
        item = host.folder_list.item(i)
        record = latest.get(item.data(PATH))
        if record and record[1]:
            meta = (f"检查 {record[2]:,} 个文件", short_time(record[1]))
            if record[3] != "done":
                meta = (state_style(record[3])[0], meta[1])
        else:
            meta = ("尚未扫描", "")
        item.setData(META, meta)
        item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, "，".join((item.data(PATH), *meta)))
    rows = host.db.conn.execute("""SELECT root_path,status,files_indexed,files_seen,started_at,errors
                                   FROM scan_jobs ORDER BY id DESC LIMIT 4""").fetchall()
    events = host.job_history
    events.clear()
    for path, status, indexed, seen, stamp, errors in rows:
        summary = f"检查 {seen:,} 个文件  ·  更新 {indexed:,} 个" if indexed else f"检查 {seen:,} 个文件"
        if errors:
            summary += f"  ·  {errors:,} 个错误"
        elif status == "done" and not indexed:
            summary += "  ·  无需更新"
        item = QListWidgetItem(Path(path).name or path)
        item.setData(META, (status, summary, short_time(stamp)))
        item.setToolTip(plain_tooltip(path))
        item.setData(Qt.ItemDataRole.AccessibleDescriptionRole,
                     "，".join((path, state_style(status)[0], summary, display_time(stamp))))
        item.setSizeHint(QSize(1, EVENT_HEIGHT))
        events.addItem(item)
    events.setVisible(bool(rows))
    events.setFixedHeight(EVENT_HEIGHT * len(rows) + 2)
    host.activity_label.setVisible(not rows or host.activity_label.text() != "还没有扫描记录")

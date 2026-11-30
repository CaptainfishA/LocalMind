"""Select conversations from an offline manifest, without loading their messages."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QLineEdit,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout,
)

from .widgets import button, label


class ExportScopeDialog(QDialog):
    def __init__(self, entries, parent=None, *, previous=None):
        super().__init__(parent)
        self.setWindowTitle("选择导入会话")
        self.resize(560, 515)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)
        self.search = QLineEdit()
        self.search.setPlaceholderText("查找会话")
        self.search.setClearButtonEnabled(True)
        layout.addWidget(self.search)
        self.list = QTreeWidget()
        self.list.setRootIsDecorated(False)
        self.list.setUniformRowHeights(True)
        self.list.setHeaderLabels(["会话", "类型", "消息数"])
        self.list.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.list.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.list.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.items = []
        for key, name, count, group in entries:
            kind = "群聊" if group is True else "单聊" if group is False else ""
            item = QTreeWidgetItem([name, kind, f"{count:,}" if count is not None else ""])
            item.setData(0, Qt.ItemDataRole.UserRole, key)
            item.setTextAlignment(2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            item.setCheckState(0, Qt.CheckState.Checked if previous is None or key in previous else Qt.CheckState.Unchecked)
            self.items.append(item)
        self.list.addTopLevelItems(self.items)
        layout.addWidget(self.list, 1)
        actions = QHBoxLayout()
        actions.addWidget(button("全选", "check", lambda: self.check_visible(True), tip="选中当前列表"))
        actions.addWidget(button("清除", "x", lambda: self.check_visible(False), tip="取消选中当前列表"))
        actions.addStretch()
        self.count = label("")
        actions.addWidget(self.count)
        layout.addLayout(actions)
        controls = QDialogButtonBox()
        cancel = controls.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        cancel.setAutoDefault(False)
        self.confirm = controls.addButton("导入所选会话", QDialogButtonBox.ButtonRole.AcceptRole)
        self.confirm.setObjectName("primaryButton")
        controls.accepted.connect(self.accept)
        controls.rejected.connect(self.reject)
        layout.addWidget(controls)
        self.list.itemChanged.connect(self.update_count)
        self.search.textChanged.connect(self.filter)
        self.update_count()

    def filter(self, text):
        query = text.strip().casefold()
        for item in self.items:
            item.setHidden(query not in item.text(0).casefold())

    def check_visible(self, checked):
        self.list.blockSignals(True)
        for item in self.items:
            if not item.isHidden():
                item.setCheckState(0, Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self.list.blockSignals(False)
        self.update_count()

    def keys(self):
        return [i.data(0, Qt.ItemDataRole.UserRole) for i in self.items if i.checkState(0) == Qt.CheckState.Checked]

    def update_count(self):
        selected = len(self.keys())
        self.count.setText(f"已选 {selected} / {len(self.items)} 个会话")
        self.confirm.setEnabled(selected > 0)

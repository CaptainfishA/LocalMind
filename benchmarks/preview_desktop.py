"""Render or interact with an isolated desktop containing synthetic office data only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter, sleep


def sample_export(root, files):
    from localmind.wuuud_export import MARKER
    name, directory = "星河项目协作群", "conversations/team"
    rows, inventory = [], {}
    def record(path):
        raw = path.read_bytes()
        key = path.relative_to(root).as_posix()
        inventory[key] = {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        return key
    for i, path in enumerate(files, 1):
        rows.append(dict(serverId=str(i), createTime=1792463400+i, renderType="file", content=path.name,
                         title=path.name, senderDisplayName="示例联系人",
                         offlineMedia=[{"kind": "file", "path": record(path)}]))
    rows.append(dict(serverId="10", createTime=1792463425, renderType="quote", quoteServerId="1",
                     content="这版报价包含客户反馈和验收安排。", senderDisplayName="示例同事"))
    chat = root / directory / "messages.json"
    chat.parent.mkdir(parents=True)
    chat.write_text(json.dumps(dict(schemaVersion=1, account="演示账号", conversation={"username":"team","displayName":name},
                                    messages=rows), ensure_ascii=False), encoding="utf-8")
    record(chat)
    (root / MARKER).write_text(json.dumps(dict(schemaVersion=1, artifactType="wechat-chat-incremental-folder",
        account="演示账号", config={"format":"json","privacyMode":False}, files=inventory,
        conversations={"team":{"directory":directory,"displayName":name,"messageCount":len(rows),"isGroup":True}}),
        ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--verify-quick-rank-cache", type=Path,
                        help="Exercise the desktop action offline with an existing M3 cache")
    parser.add_argument("--output", default="benchmarks/results/ui-v062-preview")
    args = parser.parse_args()
    if not args.interactive:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QFontDatabase
    import pymupdf
    from docx import Document
    from openpyxl import Workbook
    from localmind.db import LocalMindDB
    from localmind.embeddings import EmbeddingService
    from localmind.indexer import IndexingService
    from localmind.ocr import OcrService
    from localmind.offline_import import import_wuuud, remember_export
    from localmind.ui import MainWindow
    from localmind.wuuud_export import WuuudReader

    app = QApplication([])
    for font in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(font).exists():
            QFontDatabase.addApplicationFont(font)
    with tempfile.TemporaryDirectory(prefix="localmind-ui-preview-") as temp:
        root = Path(temp)
        export = root / "演示资料"
        files = export / "media" / "合同与报价"
        files.mkdir(parents=True)
        samples = [
            ("星河项目_报价方案.docx", "星河项目报价方案\n交付范围：产品设计、交互原型与前端实现。\n报价总计 68,000 元。项目分为调研、设计和交付三个阶段。\n本方案已经根据客户反馈更新，包含验收安排与付款节点。"),
            ("星河项目_需求确认.docx", "星河项目需求确认\n本期报价涵盖工作台、搜索页与资料管理。\n双方确认验收时间为十月底，附件中列明设计交付物。"),
            ("星河项目_会议纪要.md", "# 星河项目会议纪要\n\n本周讨论了报价方案与交付时间。需要补充页面范围、验收条件和后续维护费用。"),
            ("供应商报价对比.xlsx", "供应商,报价,交付周期\n示例设计团队,68000,四周\n示例开发团队,72000,五周"),
            ("报价审批流程.md", "# 报价审批\n\n项目负责人确认交付范围，财务审核报价金额，客户确认后进入合同签署。"),
            ("项目交付清单.md", "# 交付清单\n\n源文件、交互说明、组件规范、验收记录及报价附件。"),
            ("星河项目_验收说明.pdf", "星河项目报价与验收\n第一阶段：产品设计与交互原型\n第二阶段：前端实现与联调\n交付文件：设计源文件、组件规范、验收记录"),
        ]
        for name, content in samples:
            path = files / name
            if path.suffix == ".docx":
                document = Document()
                for line in content.splitlines():
                    document.add_paragraph(line)
                document.save(path)
            elif path.suffix == ".pdf":
                document = pymupdf.open()
                for number in range(2):
                    page = document.new_page()
                    page.draw_rect((36, 35, 559, 100), fill=(0.14, 0.48, 0.39), color=(0.14, 0.48, 0.39))
                    page.insert_text((52, 76), "星河项目 / 验收说明", fontname="china-s", fontsize=23, color=(1, 1, 1))
                    page.insert_textbox((52, 134, 540, 650), content + f"\n\n第 {number + 1} 页 · 合成预览资料",
                                        fontname="china-s", fontsize=17, lineheight=1.8)
                document.save(path)
                document.close()
            elif path.suffix == ".xlsx":
                workbook = Workbook()
                for line in content.splitlines():
                    workbook.active.append(line.split(","))
                workbook.save(path)
            else:
                path.write_text(content, encoding="utf-8")
        db = LocalMindDB(root / "preview.db")
        for key in ("privacy_accepted_v02", "weflow_privacy_accepted"):
            db.set_setting(key, "1")
        for key in ("startup_scan", "monitor_enabled", "embedding_enabled", "ocr_enabled", "reranker_enabled"):
            db.set_setting(key, "0")
        db.set_setting("search_retrieval_mode", "keyword")
        db.set_setting("model_cache_dir", str(args.verify_quick_rank_cache or root / "cache"))
        db.set_setting("reranker_runtime", "cpu")
        db.add_watched_folder(str(files))
        embedding = EmbeddingService(force_hash=True)
        indexer = IndexingService(db, embedding_service=embedding, ocr_service=OcrService(enabled=False))
        for name in ("交付清单", "会议纪要"):
            directory = root / "项目资料" / name
            directory.mkdir(parents=True)
            (directory / "目录说明.txt").write_text(name, encoding="utf-8")
            db.add_watched_folder(str(directory))
            indexer.scan_and_index([directory], include_embeddings=False)
        indexer.scan_and_index([files], include_embeddings=False)
        sample_export(export, [files / name for name, _ in samples[:3]])
        reader = WuuudReader(export)
        scope = {"account": reader.account_key, "keys": list(reader.entries)}
        imported = import_wuuud(db, export, cache_dir=root / "cache", scope=scope)
        assert imported["ready"] == 3 and not imported["errors"]
        remember_export(db, str(export), scope)
        window = MainWindow(db)
        try:
            window.setWindowTitle(window.windowTitle() + " - 界面预览（合成数据）")
            window.show()
            app.processEvents()
            window.search_input.setText("星河项目报价")
            window.run_search()
            deadline = perf_counter() + 30
            while window.search_busy and perf_counter() < deadline:
                app.processEvents()
                sleep(.01)
            assert window.results, window.search_status.text()
            output = Path(args.output).resolve()
            output.mkdir(parents=True, exist_ok=True)
            def wait_preview():
                deadline = perf_counter() + 12
                while perf_counter() < deadline:
                    app.processEvents()
                    if not window.file_preview._debounce.isActive() and window.file_preview._process is None:
                        break
                    sleep(0.01)
                app.processEvents()
            wait_preview()
            for width, height in ((1380, 860), (980, 650)):
                window.resize(width, height)
                for index in range(5):
                    window.tabs.setCurrentIndex(index)
                    app.processEvents()
                    window.grab().save(str(output / f"page-{index}-{width}.png"))
                window.tabs.setCurrentIndex(1)
                window.chat_panel.data_tabs.setCurrentIndex(1)
                app.processEvents()
                window.grab().save(str(output / f"chat-sources-{width}.png"))
                window.chat_panel.data_tabs.setCurrentIndex(0)
            window.tabs.setCurrentIndex(0)
            if args.verify_quick_rank_cache:
                from unittest.mock import patch
                from PySide6.QtWidgets import QMessageBox
                baseline = [window._result_identity(item) for item in window.results]
                def click_and_wait():
                    assert window.quick_rank_button.isEnabled()
                    window.quick_rank_button.click()
                    until = perf_counter() + 90
                    while window.search_busy and perf_counter() < until:
                        app.processEvents()
                        sleep(.01)
                    assert not window.search_busy
                with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as prompt:
                    click_and_wait()
                    assert window._displayed_request.quick_rank and not prompt.called, window.search_status.text()
                    assert "精排 4 段" in window.search_status.text()
                    for width, height in ((980, 650), (1380, 860)):
                        window.resize(width, height)
                        app.processEvents()
                        window.grab().save(str(output / f"quick-rank-{width}.png"))
                    click_and_wait()
                assert baseline == [window._result_identity(item) for item in window.results]
                assert not window._displayed_request.quick_rank and db.get_setting("reranker_enabled") == "0"
            for ext in ("pdf", "xlsx", "docx"):
                row = next(i for i, result in enumerate(window.results) if result.ext == ext)
                window.result_table.selectRow(row)
                window.show_selected_result()
                wait_preview()
                for width, height in ((1380, 860), (980, 650)):
                    window.resize(width, height)
                    app.processEvents()
                    window.grab().save(str(output / f"preview-{ext}-{width}.png"))
            window.resize(1380, 860)
            window.focus_search()
            app.processEvents()
            if args.interactive:
                app.exec()
        finally:
            window.close()
            app.processEvents()


if __name__ == "__main__":
    main()

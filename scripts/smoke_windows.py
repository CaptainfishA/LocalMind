"""Check the portable runtime using a synthetic database and the installed wheel."""

from importlib.metadata import version
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import onnxruntime
from paddleocr import PaddleOCR
from PySide6.QtWidgets import QApplication
from sentence_transformers import SentenceTransformer

from localmind import __version__
from localmind.config import default_db_path
from localmind.desktop.onboarding import SetupDialog, open_library
from localmind.runtime import detect_runtime_capabilities
from localmind.ui import MainWindow


def main() -> None:
    assert __version__ == version("localmind-demo")
    assert faiss.IndexFlatL2(2).d == 2
    assert "CPUExecutionProvider" in onnxruntime.get_available_providers()
    assert callable(PaddleOCR) and callable(SentenceTransformer)

    app = QApplication([])
    with TemporaryDirectory() as directory:
        os.environ["LOCALAPPDATA"] = str(Path(directory) / "appdata")
        setup = SetupDialog(detect_runtime_capabilities())
        setup.directory.setText(str(Path(directory) / "资料库"))
        setup.advance()
        assert setup.pages.currentIndex() == 1
        setup.advance()
        assert setup.db and setup.db.db_path == default_db_path()
        setup.db.close()
        db = open_library()
        window = MainWindow(db)
        try:
            window.show()
            app.processEvents()
            assert window.isVisible() and __version__ in window.windowTitle()
            assert not window.windowIcon().isNull()
            window.tabs.setCurrentIndex(2)
            assert window.folder_list.count() == 0 and not window.progress_log.isVisible()
        finally:
            window.close()
            app.processEvents()


if __name__ == "__main__":
    main()

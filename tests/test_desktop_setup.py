import json

import pytest
from PySide6.QtWidgets import QApplication, QDialog

from localmind.cache_manager import clear_model_cache, prepare_custom_cache_dir
from localmind.config import DB_FILENAME, default_data_dir, default_db_path, default_model_cache_dir
from localmind.db import LocalMindDB
from localmind.desktop import onboarding
from localmind.runtime import RuntimeCapabilities


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return tmp_path


def test_custom_library_reopens_and_disconnected_disk_never_becomes_empty_library(home):
    path = home / "资料"
    db = onboarding.create_library(str(path), {"embedding_device": "cpu"})
    db.close()
    reopened = onboarding.open_library()
    assert reopened.db_path == default_db_path() == path / DB_FILENAME
    assert reopened.get_setting("embedding_device") == "cpu"
    reopened.close()
    with pytest.raises(ValueError, match="已有"):
        onboarding.create_library(str(path), {})
    (path / DB_FILENAME).rename(path / "offline.db")
    with pytest.raises(FileNotFoundError):
        onboarding.open_library()
    assert not (default_data_dir() / DB_FILENAME).exists()


def test_legacy_library_bypasses_first_run(home, monkeypatch):
    db = LocalMindDB()
    db.set_setting("remember", "kept")
    db.close()
    monkeypatch.setattr(onboarding, "SetupDialog", lambda *_: pytest.fail("unexpected setup"))
    db = onboarding.open_library()
    assert db.get_setting("remember") == "kept"
    db.close()
    assert not (default_data_dir() / "storage.json").exists()


def test_cancel_then_finish_setup(home, monkeypatch):
    app = QApplication.instance() or QApplication([])
    caps = RuntimeCapabilities(True, False, None, False, ())
    monkeypatch.setattr(onboarding, "detect_runtime_capabilities", lambda: caps)
    monkeypatch.setattr(onboarding.SetupDialog, "exec", lambda _: QDialog.DialogCode.Rejected)
    assert onboarding.open_library() is None and not default_db_path().exists()
    dialog = onboarding.SetupDialog(caps)
    dialog.directory.setText(str(home / "索引"))
    dialog.advance()
    assert dialog.pages.currentIndex() == 1 and not dialog.device.model().item(2).isEnabled()
    dialog.device.setCurrentIndex(dialog.device.findData("cpu"))
    dialog.ocr.setChecked(False)
    dialog.advance()
    assert dialog.db.get_setting("embedding_device") == "cpu"
    assert dialog.db.get_setting("ocr_enabled") == dialog.db.get_setting("reranker_enabled") == "0"
    dialog.db.close()
    assert app is QApplication.instance()


def test_invalid_locations_and_cache_cleanup(home):
    with pytest.raises(ValueError):
        onboarding.library_target("relative")
    with pytest.raises(ValueError):
        onboarding.library_target(str(default_model_cache_dir() / "library"))
    cache = prepare_custom_cache_dir(home)
    with pytest.raises(ValueError):
        onboarding.library_target(str(cache / "library"))
    # An older or manually moved database may already reside under a managed cache.
    legacy = cache / "library" / DB_FILENAME
    LocalMindDB(legacy).close()
    for operation in (clear_model_cache, prepare_custom_cache_dir):
        with pytest.raises(ValueError, match="索引"):
            operation(cache, database=legacy)
    assert legacy.is_file()
    default_data_dir().mkdir(parents=True, exist_ok=True)
    (default_data_dir() / "storage.json").write_text(json.dumps({"database": "relative.db"}), encoding="utf8")
    with pytest.raises(ValueError):
        default_db_path()

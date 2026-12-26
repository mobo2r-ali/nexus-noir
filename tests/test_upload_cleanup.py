from pathlib import Path
from unittest.mock import Mock

import pytest

from database.migrations import apply_migrations
from database.repositories.knowledge_repo import create_knowledge_source
from knowledge.knowledge_manager import KnowledgeManager


def test_upload_cleanup_and_external_file_protection(tmp_path, monkeypatch):
    monkeypatch.setattr("knowledge.knowledge_manager.DATA_DIR", tmp_path)
    db_path = tmp_path / "data.db"
    apply_migrations(db_path)
    manager = KnowledgeManager(db_path=db_path)
    monkeypatch.setattr(manager, "add_file", Mock(side_effect=ValueError("Invalid file")))
    with pytest.raises(ValueError):
        manager.add_upload("broken.txt", b"broken")
    root = tmp_path / "knowledge_uploads"
    assert not list(root.iterdir())
    for path in (root / ("a" * 32) / "upload.txt", tmp_path / "original.txt"):
        Path(path.parent).mkdir(exist_ok=True)
        path.write_text("content")
        source = create_knowledge_source(title="Test", source_type="file", file_path=str(path), db_path=db_path)
        assert manager.delete_source(source)
        assert path.exists() == (path.parent == tmp_path)

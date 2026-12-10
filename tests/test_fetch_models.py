from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/fetch_models.py"


@pytest.fixture
def fetcher():
    spec = spec_from_file_location("fetch_models", SCRIPT)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_verifies_and_reuses_the_checkpoint(tmp_path, monkeypatch, fetcher):
    content = b"test checkpoint"
    calls = []

    def open_url(url, *, timeout):
        calls.append(url)
        return BytesIO(content)

    monkeypatch.setattr(fetcher, "SHA256", sha256(content).hexdigest())
    monkeypatch.setattr(fetcher, "urlopen", open_url)
    destination = tmp_path / "models/best.pt"
    assert fetcher.fetch(destination)
    assert destination.read_bytes() == content
    assert not fetcher.fetch(destination)
    assert calls == [fetcher.URL]


def test_bad_checksum_preserves_existing_file_and_cleans_staging(tmp_path, monkeypatch, fetcher):
    destination = tmp_path / "best.pt"
    destination.write_bytes(b"original")
    monkeypatch.setattr(fetcher, "urlopen", lambda *args, **kwargs: BytesIO(b"bad download"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetcher.fetch(destination)
    assert destination.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [destination]

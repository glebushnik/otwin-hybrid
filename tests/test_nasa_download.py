from hashlib import sha256
from io import BytesIO
from urllib.error import URLError

import pytest

from otwin_hybrid import nasa_data


def test_raw_timeout_uses_api(monkeypatch, tmp_path):
    payload = b"NASA data fixture"
    destination = tmp_path / "cell.mat"
    calls = []

    def open_source(request, *, timeout):
        calls.append(request.host)
        if request.host == "raw.githubusercontent.com":
            raise URLError(TimeoutError("timeout"))
        assert request.get_header("Accept") == "application/vnd.github.raw+json"
        return BytesIO(payload)

    monkeypatch.setattr(nasa_data, "urlopen", open_source)
    nasa_data.fetch_cell(destination, "cell.mat", sha256(payload).hexdigest())

    assert calls == ["raw.githubusercontent.com", "api.github.com"]
    assert destination.read_bytes() == payload


def test_invalid_content_leaves_no_download(monkeypatch, tmp_path):
    destination = tmp_path / "cell.mat"
    monkeypatch.setattr(nasa_data, "urlopen", lambda *args, **kwargs: BytesIO(b"wrong data"))

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        nasa_data.fetch_cell(destination, "cell.mat", sha256(b"expected data").hexdigest())

    assert list(tmp_path.iterdir()) == []


def test_existing_valid_file_needs_no_network(monkeypatch, tmp_path):
    for cell, payload in (("B0005", b"warm"), ("B0048", b"cold")):
        (tmp_path / f"{cell}.mat").write_bytes(payload)
        monkeypatch.setitem(nasa_data.CHECKSUMS, cell, sha256(payload).hexdigest())

    def unexpected_fetch(*args):
        pytest.fail("valid downloads should be reused")

    monkeypatch.setattr(nasa_data, "fetch_cell", unexpected_fetch)
    nasa_data.download_cells(tmp_path)

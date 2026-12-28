"""The state branch carries one encrypted blob; this is the round trip it depends on."""

import os
import shutil
import subprocess
import tarfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "state.sh")

pytestmark = pytest.mark.skipif(
    shutil.which("openssl") is None or shutil.which("bash") is None,
    reason="openssl and bash are needed to exercise the state encryption",
)


def _run(mode, src, dst, key="test-key-123"):
    env = dict(os.environ, STATE_KEY=key)
    return subprocess.run(["bash", SCRIPT, mode, str(src), str(dst)],
                          env=env, capture_output=True, text=True)


def test_round_trip_restores_the_state_directory(tmp_path):
    home = tmp_path / "home"
    (home / ".arax").mkdir(parents=True)
    (home / ".arax" / "memory.json").write_text('{"text": "owner is in Muzaffarnagar"}')
    (home / ".arax" / "events.jsonl").write_text('{"kind": "message.in"}\n')
    blob = tmp_path / "arax-state.tar"
    with tarfile.open(blob, "w") as tar:
        tar.add(home / ".arax", arcname=".arax")

    enc = tmp_path / ".arax.enc"
    result = _run("encrypt", blob, enc)
    assert result.returncode == 0, result.stderr
    raw = enc.read_bytes()
    assert b"Muzaffarnagar" not in raw          # the point of the exercise
    assert b"message.in" not in raw
    assert raw.startswith(b"Salted__")

    back = tmp_path / "back.tar"
    result = _run("decrypt", enc, back)
    assert result.returncode == 0, result.stderr
    out = tmp_path / "out"
    out.mkdir()
    with tarfile.open(back) as tar:
        tar.extractall(out)
    assert (out / ".arax" / "memory.json").read_text() == '{"text": "owner is in Muzaffarnagar"}'
    assert (out / ".arax" / "events.jsonl").read_text() == '{"kind": "message.in"}\n'


def test_wrong_key_fails_instead_of_returning_garbage(tmp_path):
    blob = tmp_path / "in.txt"
    blob.write_text("hello")
    enc = tmp_path / "x.enc"
    assert _run("encrypt", blob, enc, key="right-key").returncode == 0
    result = _run("decrypt", enc, tmp_path / "out.txt", key="wrong-key")
    assert result.returncode != 0


def test_no_key_refuses_to_run(tmp_path):
    blob = tmp_path / "in.txt"
    blob.write_text("hello")
    result = subprocess.run(["bash", SCRIPT, "encrypt", str(blob), str(tmp_path / "o.enc")],
                            env={k: v for k, v in os.environ.items() if k != "STATE_KEY"},
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert "STATE_KEY" in result.stderr

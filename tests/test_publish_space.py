import subprocess

import pytest

from scripts import publish_space


def fake_repo(root):
    for name in publish_space.CODE:
        if "." in name:
            (root / name).write_text("x")
        else:
            (root / name).mkdir()
            (root / name / "module.py").write_text("x")
    (root / "demo" / "Dockerfile").write_text("FROM python")
    (root / "LICENSE").write_text("AGPL")
    for model in publish_space.MODELS:
        (root / model).parent.mkdir(parents=True, exist_ok=True)
        (root / model).write_bytes(b"m")
    (root / "eval" / "clip.mp4").write_bytes(b"footage git does not track")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", *publish_space.CODE, ":!eval/clip.mp4"], cwd=root, check=True)


def test_the_space_gets_the_code_the_models_and_its_settings(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    fake_repo(repo)
    monkeypatch.setattr(publish_space, "ROOT", repo)
    out = tmp_path / "space"
    publish_space.main(["team/site-safety", "--out", str(out), "--dry-run"])
    assert (out / "Dockerfile").read_text() == "FROM python"
    assert all((out / m).exists() for m in publish_space.MODELS)
    assert (out / "demo" / "module.py").exists() and not (out / "eval" / "clip.mp4").exists()
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "sdk: docker" in readme and "app_port: 8000" in readme


def test_missing_models_stop_before_anything_is_written(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    fake_repo(repo)
    (repo / publish_space.MODELS[-1]).unlink()
    monkeypatch.setattr(publish_space, "ROOT", repo)
    with pytest.raises(SystemExit, match="fetch_release"):
        publish_space.main(["team/site-safety", "--out", str(tmp_path / "space"), "--dry-run"])
    assert not (tmp_path / "space").exists()

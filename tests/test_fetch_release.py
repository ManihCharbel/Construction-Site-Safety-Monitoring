import hashlib
import zipfile

from scripts import fetch_release


def make_release(folder, names, corrupt=None):
    folder.mkdir()
    lines = []
    for name in names:
        path = folder / name
        if name.endswith(".zip"):
            with zipfile.ZipFile(path, "w") as z:
                z.writestr(f"{name[:-4]}/model.ncnn.param", "param")
        else:
            path.write_bytes(name.encode())
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}")
    if corrupt:
        (folder / corrupt).write_bytes(b"changed")
    (folder / fetch_release.SUMS).write_text("\n".join(lines) + "\n")


def test_node_files_are_checked_and_placed(tmp_path):
    node = [n for n, (group, _) in fetch_release.FILES.items() if group == "node"]
    make_release(tmp_path / "release", node)
    root = tmp_path / "repo"
    args = ["--only", "node", "--from-dir", str(tmp_path / "release")]
    assert fetch_release.main(args, root=root) == 0
    ncnn = root / "weights/detector/export/yoloe26n_v2_800_ncnn_model/model.ncnn.param"
    assert ncnn.read_text() == "param"
    assert (root / "weights/ppe/chd.onnx").read_bytes() == b"chd.onnx"
    assert (root / "data/system_eval/models/chd.json").read_bytes() == b"chd.json"
    assert not (root / "data/release_download").exists()


def test_a_changed_file_is_refused(tmp_path, capsys):
    node = [n for n, (group, _) in fetch_release.FILES.items() if group == "node"]
    make_release(tmp_path / "release", node, corrupt="chd.onnx")
    root = tmp_path / "repo"
    args = ["--only", "node", "--from-dir", str(tmp_path / "release")]
    assert fetch_release.main(args, root=root) == 1
    assert "checksum does not match" in capsys.readouterr().err
    assert not (root / "weights").exists()


def test_the_benchmark_output_keeps_the_name_the_code_reads(tmp_path):
    make_release(tmp_path / "release", ["image_benchmark_raw.pkl"])
    target = fetch_release.place(
        "image_benchmark_raw.pkl", tmp_path / "release/image_benchmark_raw.pkl", tmp_path / "repo"
    )
    assert target == [tmp_path / "repo/data/image_benchmark/raw.pkl"]


def test_sums_accept_the_binary_marker():
    assert fetch_release.read_sums("abc *x.onnx\n\ndef  y.json\n") == {
        "x.onnx": "abc",
        "y.json": "def",
    }

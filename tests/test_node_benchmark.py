import pytest

from edge_camera.metrics import linux_metrics
from scripts.benchmark_node import main


@pytest.mark.parametrize("duration", ["0", "nan", "inf"])
def test_invalid_duration_fails_before_opening_model_or_video(tmp_path, duration):
    with pytest.raises(ValueError, match="positive and finite"):
        main(
            [
                "--model",
                str(tmp_path / "absent.param"),
                "--video",
                str(tmp_path / "absent.mp4"),
                "--seconds",
                duration,
                "--output",
                str(tmp_path / "result.json"),
            ]
        )
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("version", [1, 2])
def test_linux_metrics_reads_both_container_memory_layouts(version, monkeypatch):
    counters = {
        "/proc/self/status": "VmRSS: 1024 kB\nVmHWM: 2048 kB\n",
        "/proc/meminfo": "MemAvailable: 4096 kB\nSwapTotal: 2048 kB\nSwapFree: 1024 kB\n",
    }
    files = (
        (
            "memory/memory.usage_in_bytes",
            "memory/memory.max_usage_in_bytes",
            "memory/memory.limit_in_bytes",
            "memory/memory.oom_control",
        )
        if version == 1
        else ("memory.current", "memory.peak", "memory.max", "memory.events")
    )
    counters.update(
        {
            f"/sys/fs/cgroup/{name}": val
            for name, val in zip(
                files, ("1048576", "2097152", "3221225472", "oom_kill 0\n"), strict=True
            )
        }
    )
    monkeypatch.setattr("edge_camera.metrics._read", lambda name: counters.get(name, ""))
    metrics = linux_metrics()
    assert metrics["cgroup_mb"] == 1 and metrics["cgroup_peak_mb"] == 2
    assert metrics["cgroup_limit_mb"] == 3072 and metrics["cgroup_oom_kills"] == 0
    assert metrics["peak_rss_mb"] == 2 and metrics["swap_used_mb"] == 1

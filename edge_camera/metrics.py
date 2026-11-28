"""Optional Linux process, system and container measurements for node benchmarks."""

from pathlib import Path


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="ascii")
    except OSError:
        return ""


def _table(content: str, *keys: str) -> dict[str, int]:
    values = {}
    for line in content.splitlines():
        fields = line.split()
        if len(fields) >= 2 and (key := fields[0].removesuffix(":")) in keys:
            values[key] = int(fields[1])
    return values


def linux_metrics() -> dict[str, float | int | None]:
    process = _table(_read("/proc/self/status"), "VmRSS", "VmHWM")
    system = _table(_read("/proc/meminfo"), "MemAvailable", "SwapTotal", "SwapFree")
    temperature = _read("/sys/class/thermal/thermal_zone0/temp").strip()
    cgroup = {}
    for key in ("current", "peak", "max"):
        value = _read(f"/sys/fs/cgroup/memory.{key}").strip()
        cgroup[key] = int(value) / (1024 * 1024) if value.isdecimal() else None
    oom = _table(_read("/sys/fs/cgroup/memory.events"), "oom_kill")
    return {
        "rss_mb": process["VmRSS"] / 1024 if "VmRSS" in process else None,
        "peak_rss_mb": process["VmHWM"] / 1024 if "VmHWM" in process else None,
        "available_mb": system["MemAvailable"] / 1024 if "MemAvailable" in system else None,
        "swap_used_mb": (
            (system["SwapTotal"] - system["SwapFree"]) / 1024
            if "SwapTotal" in system and "SwapFree" in system
            else None
        ),
        "cgroup_mb": cgroup["current"],
        "cgroup_peak_mb": cgroup["peak"],
        "cgroup_limit_mb": cgroup["max"],
        "cgroup_oom_kills": oom.get("oom_kill"),
        "temperature_c": float(temperature) / 1000 if temperature else None,
    }

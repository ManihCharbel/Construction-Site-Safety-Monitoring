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
    cgroup_root = "/sys/fs/cgroup"
    if _read(f"{cgroup_root}/memory.current"):
        memory_files = ("memory.current", "memory.peak", "memory.max", "memory.events")
    else:
        cgroup_root += "/memory"
        memory_files = (
            "memory.usage_in_bytes",
            "memory.max_usage_in_bytes",
            "memory.limit_in_bytes",
            "memory.oom_control",
        )
    current, peak, limit = [_read(f"{cgroup_root}/{name}").strip() for name in memory_files[:3]]
    oom = _table(_read(f"{cgroup_root}/{memory_files[-1]}"), "oom_kill")
    return {
        "rss_mb": process["VmRSS"] / 1024 if "VmRSS" in process else None,
        "peak_rss_mb": process["VmHWM"] / 1024 if "VmHWM" in process else None,
        "available_mb": system["MemAvailable"] / 1024 if "MemAvailable" in system else None,
        "swap_used_mb": (
            (system["SwapTotal"] - system["SwapFree"]) / 1024
            if "SwapTotal" in system and "SwapFree" in system
            else None
        ),
        "cgroup_mb": int(current) / (1024 * 1024) if current.isdecimal() else None,
        "cgroup_peak_mb": int(peak) / (1024 * 1024) if peak.isdecimal() else None,
        # Legacy cgroups report a very large numeric sentinel for an unlimited group.
        "cgroup_limit_mb": int(limit) / (1024 * 1024)
        if limit.isdecimal() and int(limit) < 2**60
        else None,
        "cgroup_oom_kills": oom.get("oom_kill"),
        "temperature_c": float(temperature) / 1000 if temperature else None,
    }

"""100 ms hardware telemetry sampler for GPU VRAM (NVML) and Host Private RAM (psutil)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import psutil


@dataclass(frozen=True)
class TelemetrySample:
    """Single point-in-time GPU VRAM + Host RAM reading."""

    timestamp_s: float
    gpu_vram_used_mib: float | None
    gpu_vram_total_mib: float | None
    host_process_rss_mib: float
    host_system_used_mib: float


@dataclass(frozen=True)
class TelemetrySummary:
    """Aggregated peak and mean hardware telemetry over a benchmark window."""

    duration_s: float
    sample_count: int
    peak_gpu_vram_mib: float | None
    mean_gpu_vram_mib: float | None
    gpu_vram_total_mib: float | None
    peak_host_process_rss_mib: float
    mean_host_process_rss_mib: float
    peak_host_system_used_mib: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_s": round(self.duration_s, 3),
            "sample_count": self.sample_count,
            "peak_gpu_vram_mib": None
            if self.peak_gpu_vram_mib is None
            else round(self.peak_gpu_vram_mib, 2),
            "mean_gpu_vram_mib": None
            if self.mean_gpu_vram_mib is None
            else round(self.mean_gpu_vram_mib, 2),
            "gpu_vram_total_mib": None
            if self.gpu_vram_total_mib is None
            else round(self.gpu_vram_total_mib, 2),
            "peak_host_process_rss_mib": round(self.peak_host_process_rss_mib, 2),
            "mean_host_process_rss_mib": round(self.mean_host_process_rss_mib, 2),
            "peak_host_system_used_mib": round(self.peak_host_system_used_mib, 2),
        }


class HardwareTelemetrySampler:
    """Background thread sampling NVML GPU VRAM and psutil process/system RAM every 100 ms."""

    def __init__(
        self,
        pid: int | None = None,
        gpu_index: int = 0,
        interval_s: float = 0.1,
    ) -> None:
        self.pid = pid
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self.samples: list[TelemetrySample] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_t: float = 0.0
        self._nvml: Any = None
        self._nvml_handle: Any = None

    def _init_nvml(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception:
            self._nvml = None
            self._nvml_handle = None

    def _shutdown_nvml(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
            self._nvml_handle = None

    def _read_once(self) -> TelemetrySample:
        vram_used: float | None = None
        vram_total: float | None = None
        if self._nvml is not None and self._nvml_handle is not None:
            try:
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                vram_used = float(mem.used) / (1024.0 * 1024.0)
                vram_total = float(mem.total) / (1024.0 * 1024.0)
            except Exception:
                pass

        proc_rss = 0.0
        try:
            proc = psutil.Process(self.pid) if self.pid is not None else psutil.Process()
            rss_bytes = proc.memory_info().rss
            for child in proc.children(recursive=True):
                try:
                    rss_bytes += child.memory_info().rss
                except psutil.Error:
                    pass
            proc_rss = float(rss_bytes) / (1024.0 * 1024.0)
        except psutil.Error:
            proc_rss = 0.0

        vm = psutil.virtual_memory()
        sys_used = float(vm.used) / (1024.0 * 1024.0)
        return TelemetrySample(
            timestamp_s=time.monotonic() - self._start_t,
            gpu_vram_used_mib=vram_used,
            gpu_vram_total_mib=vram_total,
            host_process_rss_mib=proc_rss,
            host_system_used_mib=sys_used,
        )

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.samples.append(self._read_once())
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._init_nvml()
        self.samples.clear()
        self._stop.clear()
        self._start_t = time.monotonic()
        self.samples.append(self._read_once())
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> TelemetrySummary:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.samples.append(self._read_once())
        duration = max(0.0, time.monotonic() - self._start_t)
        self._shutdown_nvml()

        gpu_vals = [s.gpu_vram_used_mib for s in self.samples if s.gpu_vram_used_mib is not None]
        gpu_totals = [s.gpu_vram_total_mib for s in self.samples if s.gpu_vram_total_mib is not None]
        rss_vals = [s.host_process_rss_mib for s in self.samples]
        sys_vals = [s.host_system_used_mib for s in self.samples]

        return TelemetrySummary(
            duration_s=duration,
            sample_count=len(self.samples),
            peak_gpu_vram_mib=max(gpu_vals) if gpu_vals else None,
            mean_gpu_vram_mib=(sum(gpu_vals) / len(gpu_vals)) if gpu_vals else None,
            gpu_vram_total_mib=gpu_totals[0] if gpu_totals else None,
            peak_host_process_rss_mib=max(rss_vals) if rss_vals else 0.0,
            mean_host_process_rss_mib=(sum(rss_vals) / len(rss_vals)) if rss_vals else 0.0,
            peak_host_system_used_mib=max(sys_vals) if sys_vals else 0.0,
        )

    def __enter__(self) -> HardwareTelemetrySampler:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

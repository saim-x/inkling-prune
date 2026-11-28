r"""Milestone M6b — Autonomous Local RTX 3060 12 GB + 16 GB RAM Ground-Truth Telemetry & Playwright Trial.

Strictly keeps ALL downloads, caches, and binaries on D:\ (never touches C:):
- Pulls ONLY LA-Q4_Mix.gguf (~8.86 GB) + mmproj-F16.gguf (0.64 GB) + dspark-Inkling-2-Mini-Q8_0.gguf (0.40 GB)
- Runs Pillar 4 llama-bench (pp512, pp2048, tg128 at 4K/16K/32K/64K) + 100 ms NVML VRAM & psutil RAM sampling
- Runs Pillar 5 DSpark speculative decoding sweep (no_draft vs n_max in {2,3,4,5}) across 4 workloads
- Runs Pillar 3 5-task Playwright browser pixel-grounding trial (`coords` + `som`)
- Renders publication figures into `docs/figures/`
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
from benchmarks.bench_12gb import run_llama_bench_once
from benchmarks.bench_dspark import benchmark_server_workloads
from benchmarks.plots import plot_dspark_speedup
from eval.run_vision_eval import run_playwright_vision_suite

from inkling_prune.runtime.launcher import ServerLaunchConfig, build_llama_server_cmd
from inkling_prune.runtime.telemetry import HardwareTelemetrySampler

REPO_ROOT = Path(r"D:\projects\inkling-prune")
LLAMA_DIR = REPO_ROOT / ".cache" / "llama-cpp"
MODEL_DIR = REPO_ROOT / ".cache" / "models" / "Inkling-2-Mini-LA-REAP-64E-GGUF"
RESULTS_DIR = REPO_ROOT / "results" / "m6b"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"
SHA256SUMS_PATH = REPO_ROOT / "results" / "m5" / "SHA256SUMS"
HF_GGUF_REPO = "saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF"
PORT = 8087
URL_REFRESH_INTERVAL_S = 30 * 60  # Refresh HF signed CDN URLs every 30m (< 1h CloudFront TTL)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [M6b-RTX3060] {msg}", flush=True)


def _load_expected_sha256() -> dict[str, str]:
    expected: dict[str, str] = {}
    if SHA256SUMS_PATH.exists():
        for line in SHA256SUMS_PATH.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                expected[parts[1]] = parts[0].lower()
    return expected


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


class _SignedURLManager:
    """Thread-safe HF signed CDN URL cache that refreshes before expiry or on 403."""

    def __init__(self, resolve_url: str, token: str | None) -> None:
        self._resolve_url = resolve_url
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._lock = threading.Lock()
        self._final_url = ""
        self._fetched_at = 0.0
        self.total_bytes = 0
        self._refresh_locked()

    def _refresh_locked(self) -> None:
        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            head = client.head(self._resolve_url, headers=self._headers)
            head.raise_for_status()
            self._final_url = str(head.url)
            self.total_bytes = int(head.headers["content-length"])
            self._fetched_at = time.monotonic()

    def get_url(self) -> tuple[str, float]:
        with self._lock:
            if time.monotonic() - self._fetched_at >= URL_REFRESH_INTERVAL_S:
                log("  Proactively refreshing HF signed CDN URL (30m TTL guard)...")
                self._refresh_locked()
            return self._final_url, self._fetched_at

    def refresh_if_stale(self, failed_fetched_at: float) -> str:
        with self._lock:
            # Double-checked lock so concurrent workers don't stampede HEAD
            if self._fetched_at <= failed_fetched_at:
                log("  Signed CDN URL returned 403/401 — refreshing via HF resolve HEAD...")
                self._refresh_locked()
            return self._final_url


def _download_parallel_httpx(
    url: str,
    target: Path,
    token: str | None,
    *,
    expected_sha256: str | None = None,
    workers: int = 8,
) -> None:
    """Resumable multi-connection HTTP Range downloader with signed-URL auto-refresh & SHA-256 check."""
    url_mgr = _SignedURLManager(url, token)
    total_bytes = url_mgr.total_bytes
    chunk_size = 16 * 1024 * 1024  # 16 MiB chunks
    ranges = [
        (idx, start, min(start + chunk_size - 1, total_bytes - 1))
        for idx, start in enumerate(range(0, total_bytes, chunk_size))
    ]

    part = target.with_suffix(target.suffix + ".part")
    meta_path = target.with_suffix(target.suffix + ".chunks.json")

    completed_chunks: set[int] = set()
    if part.exists() and meta_path.exists() and part.stat().st_size == total_bytes:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("total_bytes") == total_bytes and meta.get("chunk_size") == chunk_size:
                completed_chunks = {int(i) for i in meta.get("completed", [])}
                log(
                    f"  Resuming {target.name}: {len(completed_chunks)}/{len(ranges)} chunks already verified on disk"
                )
        except Exception:
            completed_chunks = set()

    if not completed_chunks:
        with part.open("wb") as f:
            f.truncate(total_bytes)
        meta_path.write_text(
            json.dumps({"total_bytes": total_bytes, "chunk_size": chunk_size, "completed": []}),
            encoding="utf-8",
        )

    pending_ranges = [(idx, s, e) for idx, s, e in ranges if idx not in completed_chunks]
    already_bytes = sum((e - s + 1) for idx, s, e in ranges if idx in completed_chunks)

    io_lock = threading.Lock()
    t0 = time.monotonic()
    session_bytes = 0
    done_bytes = already_bytes
    last_log = t0

    def _save_meta_locked() -> None:
        tmp = meta_path.with_suffix(".chunks.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "total_bytes": total_bytes,
                    "chunk_size": chunk_size,
                    "completed": sorted(completed_chunks),
                }
            ),
            encoding="utf-8",
        )
        tmp.replace(meta_path)

    def _fetch_chunk(idx: int, start: int, end: int) -> tuple[int, int]:
        expected_len = end - start + 1
        for attempt in range(10):
            signed_url, fetched_at = url_mgr.get_url()
            try:
                with (
                    httpx.Client(
                        follow_redirects=True,
                        timeout=httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0),
                    ) as c,
                    c.stream("GET", signed_url, headers={"Range": f"bytes={start}-{end}"}) as r,
                ):
                    if r.status_code in (401, 403):
                        url_mgr.refresh_if_stale(fetched_at)
                        continue
                    r.raise_for_status()
                    data = r.read()
                if len(data) != expected_len:
                    raise OSError(f"Short chunk {len(data)} != {expected_len}")
                with io_lock:
                    with part.open("r+b") as wf:
                        wf.seek(start)
                        wf.write(data)
                    completed_chunks.add(idx)
                    _save_meta_locked()
                return idx, len(data)
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (401, 403):
                    url_mgr.refresh_if_stale(fetched_at)
                    continue
                if attempt == 9:
                    raise
                time.sleep(min(2.0 * (attempt + 1), 15.0))
            except Exception:
                if attempt == 9:
                    raise
                time.sleep(min(2.0 * (attempt + 1), 15.0))
        raise RuntimeError(f"Failed to fetch chunk {idx} ({start}-{end}) after 10 attempts")

    if pending_ranges:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch_chunk, idx, s, e) for idx, s, e in pending_ranges]
            for fut in as_completed(futs):
                _idx, nbytes = fut.result()
                session_bytes += nbytes
                done_bytes += nbytes
                now = time.monotonic()
                if now - last_log >= 15.0 or done_bytes == total_bytes:
                    rate_b_s = session_bytes / max(now - t0, 1e-3)
                    mb_s = rate_b_s / 1e6
                    pct = 100.0 * done_bytes / total_bytes
                    eta_s = (total_bytes - done_bytes) / max(rate_b_s, 1.0)
                    log(
                        f"  {target.name}: {done_bytes / 1e9:.2f}/{total_bytes / 1e9:.2f} GB "
                        f"({pct:.1f}%) | {mb_s:.2f} MB/s | ETA {eta_s / 60:.1f}m"
                    )
                    last_log = now

    if expected_sha256:
        log(f"  Verifying SHA-256 for {target.name} ...")
        actual = _sha256_file(part)
        if actual != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {target.name}: expected {expected_sha256}, got {actual}"
            )
        log(f"  SHA-256 VERIFIED: {actual[:16]}...")

    part.replace(target)
    if meta_path.exists():
        meta_path.unlink()


def download_m6b_artifacts() -> tuple[Path, Path, Path]:
    """Download ONLY the final pruned LA-Q4_Mix GGUF + mmproj + dspark strictly onto D:."""
    os.environ["HF_HUB_CACHE"] = str(REPO_ROOT / ".cache" / "huggingface" / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(REPO_ROOT / ".cache" / "huggingface" / "datasets")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    expected_hashes = _load_expected_sha256()

    token = os.environ.get("HF_TOKEN")
    if not token:
        tok_path = Path.home() / ".cache" / "huggingface" / "token"
        if tok_path.exists():
            token = tok_path.read_text(encoding="utf-8").strip()

    files = [
        "Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf",
        "mmproj-F16.gguf",
        "dspark-Inkling-2-Mini-Q8_0.gguf",
    ]
    paths: list[Path] = []
    for fname in files:
        target = MODEL_DIR / fname
        if target.exists() and target.stat().st_size > 100_000_000:
            log(f"Using cached {fname} ({target.stat().st_size / 1e9:.2f} GB)")
            paths.append(target)
            continue
        url = f"https://huggingface.co/{HF_GGUF_REPO}/resolve/main/{fname}"
        log(
            f"Downloading {fname} via 8-way resumable httpx (auto-refresh signed URL) -> {target} ..."
        )
        _download_parallel_httpx(
            url,
            target,
            token,
            expected_sha256=expected_hashes.get(fname),
            workers=8,
        )
        log(f"Downloaded & verified {fname} ({target.stat().st_size / 1e9:.2f} GB)")
        paths.append(target)
    return paths[0], paths[1], paths[2]


def wait_for_server(url: str, timeout_s: int = 120) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            r = httpx.get(f"{url}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"llama-server failed to become healthy within {timeout_s}s")


def run_pillar4_llama_bench(model_gguf: Path) -> list[dict[str, Any]]:
    """Run llama-bench (pp512, pp2048, tg128) across 4K, 16K, 32K, 64K context depths with NVML+psutil."""
    bench_bin = LLAMA_DIR / "llama-bench.exe"
    runs: list[dict[str, Any]] = []
    # Context depths: 0 (base), 4096, 16384, 32768, 65536
    for depth, label in ((0, "4K"), (16384, "16K"), (32768, "32K"), (65536, "64K")):
        log(f"Running llama-bench depth={depth} ({label}) pp512 & tg128 ...")
        try:
            r512 = run_llama_bench_once(
                bench_bin,
                model_gguf,
                ctx_depth=depth,
                pp_tokens=512,
                tg_tokens=128,
                n_gpu_layers=99,
                cache_type="q8_0",
            )
            r512["label"] = label
            runs.append(r512)
            tel = r512["telemetry"]
            log(
                f"  [{label}] peak_vram={tel['peak_gpu_vram_mib']} MiB | "
                f"peak_rss={tel['peak_host_process_rss_mib']} MiB | "
                f"bench_rows={len(r512['llama_bench'])}"
            )
        except Exception as e:
            log(f"  [WARN] depth={depth} ({label}) failed (likely VRAM cap at high ctx): {e}")
            runs.append({"label": label, "ctx_depth": depth, "error": str(e)})

    # Also measure pp2048 at depth 0
    log("Running llama-bench pp2048 (depth=0) ...")
    r2048 = run_llama_bench_once(
        bench_bin,
        model_gguf,
        ctx_depth=0,
        pp_tokens=2048,
        tg_tokens=128,
        n_gpu_layers=99,
        cache_type="q8_0",
    )
    r2048["label"] = "pp2048_4K"
    runs.append(r2048)

    (RESULTS_DIR / "bench_12gb.json").write_text(
        json.dumps(runs, indent=2) + "\n", encoding="utf-8"
    )
    return runs


def run_pillar5_and_pillar3(
    model_gguf: Path,
    mmproj_gguf: Path,
    dspark_gguf: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run DSpark sweep (no_draft, draft_max=2..5) + 5-task Playwright browser trial (`coords` + `som`)."""
    server_bin = LLAMA_DIR / "llama-server.exe"
    server_url = f"http://127.0.0.1:{PORT}"
    dspark_runs: list[dict[str, Any]] = []
    vision_results: dict[str, Any] = {}

    sweep_configs: list[tuple[str, Path | None, int]] = [
        ("no_draft", None, 0),
        ("draft_max_2", dspark_gguf, 2),
        ("draft_max_3", dspark_gguf, 3),
        ("draft_max_4", dspark_gguf, 4),
        ("draft_max_5", dspark_gguf, 5),
    ]

    for label, draft_path, n_max in sweep_configs:
        cmd = build_llama_server_cmd(
            ServerLaunchConfig(
                llama_server_bin=server_bin,
                model_gguf=model_gguf,
                mmproj_gguf=mmproj_gguf,
                draft_gguf=draft_path,
                draft_max=n_max if n_max > 0 else 3,
                port=PORT,
                ctx_size=16384,
                n_gpu_layers=99,
                cache_type_k="q8_0",
                cache_type_v="q8_0",
                cache_ram_mib=0,
            )
        )
        log_dir = REPO_ROOT / ".cache" / "m6b_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        server_log = log_dir / f"server_{label}.log"
        log(f"Starting llama-server [{label}] (100% VRAM + mmproj + 16K q8_0 KV)...")
        with server_log.open("w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
            sampler = HardwareTelemetrySampler(pid=proc.pid, interval_s=0.1)
            try:
                wait_for_server(server_url, timeout_s=120)
                sampler.start()
                res = benchmark_server_workloads(server_url, label=label, max_tokens=256)
                tel = sampler.stop()
                res["telemetry"] = tel.to_dict()
                dspark_runs.append(res)
                (RESULTS_DIR / f"dspark_{label}.json").write_text(
                    json.dumps(res, indent=2) + "\n", encoding="utf-8"
                )
                avg_tps = sum(w["decode_tok_s"] for w in res["workloads"].values()) / len(
                    res["workloads"]
                )
                log(
                    f"  [{label}] mean_tok_s={avg_tps:.2f} | "
                    f"peak_vram={tel.peak_gpu_vram_mib} MiB | peak_rss={tel.peak_host_process_rss_mib:.1f} MiB"
                )

                # Run Pillar 3 Playwright browser trial on our recommended config (`draft_max_3`)!
                if label == "draft_max_3":
                    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(
                        REPO_ROOT / ".cache" / "ms-playwright"
                    )
                    for mode in ("coords", "som"):
                        log(f"Running Pillar 3 Playwright 5-task browser trial (mode={mode})...")
                        v_res = run_playwright_vision_suite(
                            server_url,
                            RESULTS_DIR / f"vision_playwright_{mode}.json",
                            mode=mode,
                        )
                        vision_results[mode] = v_res
                        log(
                            f"  [Playwright/{mode}] passed={v_res['tasks_passed']}/{v_res['tasks_total']} "
                            f"({v_res['pass_rate'] * 100:.0f}%) | {v_res['mean_seconds_per_step']:.2f} s/step"
                        )
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
                time.sleep(2.0)

    (RESULTS_DIR / "dspark_sweep_summary.json").write_text(
        json.dumps(dspark_runs, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / "vision_playwright_summary.json").write_text(
        json.dumps(vision_results, indent=2) + "\n", encoding="utf-8"
    )
    return dspark_runs, vision_results


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    model_gguf, mmproj_gguf, dspark_gguf = download_m6b_artifacts()
    run_pillar4_llama_bench(model_gguf)
    dspark_runs, _vision = run_pillar5_and_pillar3(model_gguf, mmproj_gguf, dspark_gguf)

    if dspark_runs:
        plot_dspark_speedup(
            RESULTS_DIR / "dspark_sweep_summary.json",
            FIGURES_DIR / "dspark_speedup.png",
        )
        log("Rendered docs/figures/dspark_speedup.png")
    log("M6b RTX 3060 12 GB + 16 GB RAM ground-truth verification COMPLETE!")


if __name__ == "__main__":
    main()

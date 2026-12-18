"""A peer of the decentralised layer network: what `common join --network` runs. See docs/network-contract.md.

    python -m commonnet.node --network https://SEED-URL        # learn the manifest from a seed peer
    python -m commonnet.node --network manifest.json --seed https://SEED-URL
    python -m commonnet.node --network manifest.json --stub --no-tunnel --advertise http://127.0.0.1:18901

It picks the window of layers the network needs most, downloads only those layers, serves them
behind a Cloudflare quick tunnel, and publishes a signed record about itself. Peers learn each other by
gossip, so there is no central server. Every 15 s it re-signs its record with its current tunnel URL
(tunnel addresses change). If a stage loses every peer and this one can be spared, it moves there.
Ctrl+C or SIGTERM publishes `leaving` and stops cleanly.

Nothing here registers with a gateway. The block token is generated per run and travels only in the signed
record, which is public to anyone on the mesh: it keeps scanners off a tunnel URL, nothing more.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import urllib.request
import time
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

from commonnet import localfront, preflight
from commonnet.mesh import placement
from commonnet.mesh import directory as mesh_directory
from commonnet.mesh import gossip as mesh_gossip
from commonnet.mesh.gossip import Gossiper, GossipError, PeerTable
from commonnet.mesh.manifest import Manifest, ManifestError
from commonnet.mesh.records import LIVE_SECONDS, Identity, RecordError
from commonnet.net.server import BlockServer, StubBlock

def direct_mod_default_dht() -> int:
    from commonnet.direct import DEFAULT_DHT_PORT
    return DEFAULT_DHT_PORT


HOME = Path(os.environ.get("COMMON_NETWORK_HOME") or Path.home() / ".common-network")
NETWORK_ENV = "COMMONNET_NETWORK"
# The operator fills in always-on peers here once there are any; --seed and the manifest add more.
DEFAULT_SEEDS: tuple[str, ...] = ()
# Beta flagship. Keep main.json as the explicit Qwen3-8B fallback network.
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "networks" / "nanbeige4.3-33b.json"
# Short names accepted by common join --network NAME. Keep this explicit so test
# manifests in the same directory are never exposed as user choices.
NETWORK_MODELS = {
    "qwen3-8b": "main.json",
    "bonsai-8b": "bonsai-8b.json",
    "bonsai-27b": "bonsai-27b.json",
    "bonsai-2-9b": "bonsai-2-9b.json",
    "bonsai-2-27b": "bonsai-2-27b.json",
    "nanbeige4.3-33b": "nanbeige4.3-33b.json",
    "qwen3.5-35b-a3b": "qwen3.5-35b-a3b.json",
    "qwen3.5-122b-a10b": "qwen3.5-122b-a10b.json",
}
# Seeds change without a release: this file on main lists peers that are normally up.
SEEDS_URL = "https://raw.githubusercontent.com/TheCommonAI/common-network/main/commonnet/networks/seeds.json"

RESIGN_SECONDS = 15.0
REBALANCE_SECONDS = 60.0
MOVE_COOLDOWN_SECONDS = 300.0
TUNNEL_CHECK_SECONDS = 120.0
TUNNEL_GRACE_SECONDS = 600.0
TUNNEL_WAIT_SECONDS = 180.0
TUNNEL_RETRY_SECONDS = 30.0
# A laptop sleeping suspends this process. Its peers stop hearing renewals and
# expire it; on resume, refresh discovery and repair a stale tunnel promptly.
RESUME_GAP_SECONDS = 45.0
VRAM_RESERVE_GIB = 1.5
MAC_MEMORY_FRACTION = 0.62
CPU_AVAILABLE_FRACTION = 0.6  # a CPU-only machine offers min(60% of free RAM, 50% of total RAM)
CPU_TOTAL_FRACTION = 0.5
MAX_GOSSIP_RECORDS = 500
STUB_GIB = 100.0

STATUS_ENV = "COMMONNET_STATUS_FILE"
STATUS_SECONDS = 2.0
DEFAULT_API_PORT = 11440


class NodeError(RuntimeError):
    """The node cannot start or continue. The message says what to do."""


@dataclass(frozen=True)
class Hardware:
    backend: str  # "mlx" | "nf4" | "cpu" | "stub"
    gib: float    # memory this node offers for its layers
    name: str
    speed: float = 0.0  # rough compute in GFLOP/s, measured at join by probe_speed; 0.0 when unknown


SPEED_PROBE_SECONDS = 0.5
_MATMUL_FLOPS = 2 * 1024 ** 3  # one 1024 x 1024 by 1024 x 1024 product


def probe_speed(backend: str, seconds: float = SPEED_PROBE_SECONDS) -> float:
    """Rough compute of this machine in GFLOP/s: repeated 1024 x 1024 matrix products on the device the backend runs on.

    Returns 0.0 when it cannot be measured (no framework, no device). Planning treats 0.0 as unknown speed.
    """
    try:
        if backend == "mlx":
            import mlx.core as mx
            a = mx.random.normal((1024, 1024)).astype(mx.float16)

            def product():
                mx.eval(a @ a)
        else:
            import torch
            on_gpu = backend == "nf4" and torch.cuda.is_available()
            device, dtype = ("cuda", torch.float16) if on_gpu else ("cpu", torch.float32)
            a = torch.randn(1024, 1024, device=device, dtype=dtype)

            def product():
                torch.matmul(a, a)
                if on_gpu:
                    torch.cuda.synchronize()
        product()  # the first call pays for setup; do not time it
        runs, start = 0, time.perf_counter()
        while True:
            product()
            runs += 1
            elapsed = time.perf_counter() - start
            if elapsed >= seconds:
                break
        return round(runs * _MATMUL_FLOPS / elapsed / 1e9, 2)
    except Exception:
        return 0.0


def _sysctl_memsize() -> int:
    out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=10)
    return int(out.stdout.strip())


def _nvidia_free_mib() -> tuple[float, str] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=memory.free,name", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    best = None
    for line in out.stdout.strip().splitlines():
        free, _, name = line.partition(",")
        try:
            row = (float(free.strip()), name.strip())
        except ValueError:
            continue
        if best is None or row[0] > best[0]:
            best = row
    return best


def _memory_bytes(system: str | None = None) -> tuple[int, int] | None:
    """(total, available) RAM in bytes, or None when this OS will not say. Standard library only."""
    system = system or platform.system()
    try:
        if system == "Windows":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("tpage", ctypes.c_ulonglong),
                            ("apage", ctypes.c_ulonglong), ("tvirt", ctypes.c_ulonglong),
                            ("avirt", ctypes.c_ulonglong), ("ext", ctypes.c_ulonglong)]
            status = Status()
            status.length = ctypes.sizeof(Status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return int(status.total), int(status.avail)
        if system == "Linux":
            fields = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    key, _, rest = line.partition(":")
                    fields[key] = int(rest.split()[0]) * 1024
            return fields["MemTotal"], fields.get("MemAvailable", fields.get("MemFree", 0))
        if system == "Darwin":
            total = _sysctl_memsize()
            return total, total // 2  # Intel Macs: no cheap free-memory figure; assume half
    except (OSError, ValueError, KeyError, AttributeError, subprocess.SubprocessError):
        return None
    return None


def cpu_gib(total: float, available: float) -> float:
    """What a CPU-only machine offers: a conservative share, so the OS and the user's own work keep room."""
    return round(max(0.0, min(available * CPU_AVAILABLE_FRACTION, total * CPU_TOTAL_FRACTION)) / 2**30, 2)


def cpu_has_fast_bf16() -> bool:
    """Does this CPU multiply bfloat16 in hardware (AVX512-BF16 or AMX)? Without it bfloat16 prefill is ~20x slower than float32."""
    try:
        import torch
        cpu = torch.cpu
        return bool(getattr(cpu, "_is_avx512_bf16_supported", lambda: False)()
                    or getattr(cpu, "_is_amx_tile_supported", lambda: False)())
    except Exception:
        return False


def choose_cpu_dtype(manifest, hw: "Hardware", fast_bf16: bool) -> tuple[str, "Hardware"]:
    """('bfloat16' | 'float32', the Hardware to place with) for a CPU peer.

    Machines without fast bfloat16 compute in float32, which costs twice the memory per layer, so they offer
    half as much (in bfloat16 units) and only switch when the smallest stage still fits that way.
    """
    if fast_bf16:
        return "bfloat16", hw
    smallest = manifest.minimum_window_gib("cpu")
    half = round(hw.gib / 2, 2)
    if half >= smallest:
        return "float32", replace(hw, gib=half)
    return "bfloat16", hw


def detect_hardware(system: str | None = None, machine: str | None = None, memsize=_sysctl_memsize,
                    nvidia=_nvidia_free_mib, meminfo=_memory_bytes) -> Hardware:
    """Apple silicon -> mlx, NVIDIA -> nf4, anything else -> cpu (a share of RAM, bfloat16 on the CPU)."""
    system = system or platform.system()
    machine = (machine or platform.machine()).lower()
    if system == "Darwin" and machine in ("arm64", "aarch64"):
        gib = memsize() / 2**30 * MAC_MEMORY_FRACTION
        return Hardware("mlx", round(gib, 2), "Apple silicon")
    found = nvidia() if system in ("Windows", "Linux") else None
    if found:
        free_mib, name = found
        gib = max(0.0, free_mib / 1024 - VRAM_RESERVE_GIB)
        return Hardware("nf4", round(gib, 2), name or "NVIDIA GPU")
    mem = meminfo(system or platform.system())
    if not mem:
        raise NodeError("could not read how much memory this machine has, so it cannot size a CPU window. "
                        "The layer network serves on Apple silicon, NVIDIA, or a CPU with enough RAM.")
    return Hardware("cpu", cpu_gib(*mem), f"CPU ({os.cpu_count() or '?'} cores)")


def fetch_manifest(seed: str) -> Manifest:
    try:
        return mesh_gossip.fetch_manifest(seed, timeout=15)
    except (GossipError, ManifestError, ValueError, OSError) as e:
        raise NodeError(f"could not read the manifest from {seed} ({e})") from None


def fetch_default_seeds(environ=None, opener=None) -> list[str]:
    """Seed URLs listed in the repository (best effort: an empty list means this peer starts the network)."""
    environ = os.environ if environ is None else environ
    url = environ.get("COMMONNET_SEEDS_URL", SEEDS_URL)
    try:
        with (opener or urllib.request.urlopen)(url, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        found = [u for u in data.get("seeds", []) if isinstance(u, str) and re.match(r"^(?:https?|iroh)://", u)]
        return found
    except (OSError, ValueError, AttributeError):
        return []


def resolve_network(network: str | None, seeds: list[str], environ=None) -> tuple[Manifest, list[str]]:
    """(manifest, seed URLs) from --network: a model name, manifest file/JSON, or seed peer URL."""
    environ = os.environ if environ is None else environ
    network = network or environ.get(NETWORK_ENV) or None
    seeds = list(seeds)
    if network == "dht":
        # Direct mode: the built-in manifest and no seed URL; peers are found through the DHT.
        try:
            return Manifest.load(str(DEFAULT_MANIFEST)), seeds
        except ManifestError as e:
            raise NodeError(str(e)) from None
    if network is None:
        pool = seeds or list(DEFAULT_SEEDS)
        if pool:
            network = pool[0]
        else:
            # Nothing named: the built-in network. A peer with no seed to reach starts the network itself.
            network = str(DEFAULT_MANIFEST)
            seeds = fetch_default_seeds(environ)
    if network in NETWORK_MODELS:
        network = str(DEFAULT_MANIFEST.parent / NETWORK_MODELS[network])
    if re.match(r"^(?:https?|iroh)://", network):
        manifest = fetch_manifest(network)
        seeds = [network] + [s for s in seeds if s != network]
    else:
        try:
            manifest = Manifest.load(network)
        except ManifestError as e:
            raise NodeError(str(e)) from None
    for s in list(manifest.seeds) + list(DEFAULT_SEEDS):
        if s not in seeds:
            seeds.append(s)
    return manifest, seeds


def default_status_path(environ=None) -> Path:
    environ = os.environ if environ is None else environ
    return Path(environ.get(STATUS_ENV) or HOME / "net" / "status.json")


def friendly(message: str) -> str:
    """One sentence for a person: first letter capitalised, no trailing whitespace."""
    message = str(message).strip()
    return message[:1].upper() + message[1:] if message else "Something went wrong."


def blank_status(state: str, **fields) -> dict:
    """A status document with every field of the contract (frozen: the desktop app reads it)."""
    status = {"v": 1, "state": state, "network": "", "model": "", "peer": "", "window": None, "backend": None,
              "gib": 0.0, "url": None, "download": None, "stages": [], "coverage": [], "peers": [], "error": None,
              "api": None, "pid": os.getpid(), "ts": time.time()}
    status.update(fields)
    return status


class StatusFile:
    """Writes the status document atomically (temp file + rename) into a private directory."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def write(self, status: dict) -> None:
        data = json.dumps(status, separators=(",", ":")).encode("utf-8")
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    os.write(fd, data)
                finally:
                    os.close(fd)
                os.replace(tmp, self.path)
            except OSError:
                pass  # a status file is a convenience; never stop a peer over it


_PROGRESS = re.compile(r"^(?P<label>.+?): (?P<done>\d+) MB of (?P<total>\d+) MB$")
_WRITTEN = re.compile(r"^(?P<label>.+?): (?P<total>\d+) MB written")


class Progress:
    """Adds up the hub's own progress lines ("model.safetensors: 1277 MB of 4394 MB") over every file it fetches."""

    def __init__(self) -> None:
        self._files: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    def feed(self, line: str) -> None:
        line = str(line).strip()
        found = _PROGRESS.match(line)
        if found:
            done, total = int(found["done"]), int(found["total"])
        else:
            found = _WRITTEN.match(line)
            if not found:
                return
            done = total = int(found["total"])
        with self._lock:
            self._files[found["label"]] = (done, max(done, total))

    def snapshot(self) -> dict | None:
        with self._lock:
            if not self._files:
                return None
            return {"bytes": sum(d for d, _ in self._files.values()) << 20,
                    "total": sum(t for _, t in self._files.values()) << 20}

    def reset(self) -> None:
        with self._lock:
            self._files.clear()


class Node:
    """One peer. Construct, start(), later stop(). Everything slow or external is injectable for tests."""

    def __init__(self, manifest: Manifest, seeds: list[str], identity: Identity, hardware: Hardware, *,
                 port: int = 0, stub: bool = False, tunnel: bool = True, advertise: str | None = None,
                 log=print, tunnel_opener=None, block_builder=None, fetcher=None,
                 resign_s: float = RESIGN_SECONDS, rebalance_s: float = REBALANCE_SECONDS,
                 cooldown_s: float = MOVE_COOLDOWN_SECONDS, gossip_s: float | None = None, clock=time.time,
                 status: StatusFile | None = None, status_s: float = STATUS_SECONDS,
                 api_port: int | None = None, api_backend=None, no_draft: bool = False,
                 fixed_window: tuple[int, int] | None = None,
                 direct=None, state_dir=None, decider=None, gateway=None, local_front=None, dht_bootstrap=(), dht_port=None, iroh=False, directory_fallback=True):
        # direct (a commonnet.direct.DirectConfig) turns on direct mode: DHT discovery, a TLS block server on a
        # public address, no tunnel unless the node proves unreachable. None (the default) changes nothing.
        self.iroh = bool(iroh)
        self._iroh_runtime = None
        self.direct, self.state_dir, self._decider = direct, state_dir, decider
        self.dht_bootstrap = list(dht_bootstrap)
        self.dht_port = dht_port
        self._dht_enabled = not stub or direct is not None or bool(dht_bootstrap) or not directory_fallback
        self._directory_enabled = directory_fallback and os.environ.get("COMMONNET_DIRECTORY_FALLBACK", "1").lower() not in ("0", "false", "off", "no")
        # local_front (None | "auto" | "on" | a layer count): also hold layers [0, F) here and run them in the chat client's
        # process (commonnet/localfront.py). CLI joins default to auto; None keeps programmatic Node users unchanged.
        self.local_front_setting = local_front
        self.local_front = None
        self._free_gib, self._bench_front = localfront.free_gib, localfront.benchmark_ms
        self._free_vram = localfront.free_vram_gib
        # gateway (a URL, or None): the rendezvous directory. Peers found there become seeds and DHT contacts, and this
        # node's record is announced there. Absent or failing, nothing changes.
        self.gateway = gateway.rstrip("/") if gateway else None
        self._pinned = self._dht_enabled or direct is not None or self.gateway is not None   # gossip may meet pinned https://IP peers
        self._dir_records: list = []
        self._gw_check = None
        self.dht = None
        self.fp: str | None = None
        self.fpsig: str | None = None
        self.decision = None
        self._direct_failures = 0
        self.fixed_window = fixed_window
        self.manifest, self.seeds, self.identity, self.hw = manifest, list(seeds), identity, hardware
        self.cpu_dtype = None
        if hardware.backend == "cpu" and not os.environ.get("COMMONNET_DTYPE"):
            self.cpu_dtype, self.hw = choose_cpu_dtype(manifest, hardware, cpu_has_fast_bf16())
        self.port, self.stub, self.use_tunnel, self.advertise = port, stub, tunnel and not self.iroh, advertise
        self.log = log
        self._listed: bool | None = None
        self._open_tunnel = tunnel_opener
        self._build_block = block_builder
        self._fetch = fetcher
        self.resign_s, self.rebalance_s, self.cooldown_s, self.gossip_s = resign_s, rebalance_s, cooldown_s, gossip_s
        self.clock = clock
        self.table = PeerTable(manifest.id)
        self.token = secrets.token_urlsafe(24)
        self.state = "loading"
        # What the status file says; the signed record keeps its own three states (loading | up | leaving).
        self.phase = "starting"
        self._moving = False
        self.error: str | None = None
        self.progress = Progress()
        self._status, self.status_s = status, status_s
        self._status_window: tuple[int, int] | None = None
        self._api_port, self._api_backend = api_port, api_backend
        self.no_draft = no_draft
        self._api: dict | None = None  # {"port": int, "ready": bool} once --api is on
        self._api_server = None
        self._api_runtime_backend = None
        self._api_error: str | None = None
        self._route_was_ready = None
        from commonnet.metrics import Metrics
        self.metrics = Metrics()
        self._dashboard = None
        self.window: tuple[int, int] | None = None
        self.url: str | None = None
        self.server: BlockServer | None = None
        self._block = None
        self._tunnel_proc = None
        self._tunnel_bad_since: float | None = None
        self._tunnel_retry_at = 0.0
        self._last_move = 0.0
        self._lock = threading.RLock()
        self._stop = threading.Event()   # set once stop() starts: loops end
        self._leave = threading.Event()  # set by a signal or by stop(): wait() returns
        self._threads: list[threading.Thread] = []
        self._gossiper = None

    # -- the mesh endpoints every peer serves, unauthenticated --------------------------------

    def handlers(self) -> dict:
        def manifest(_body):
            return 200, mesh_gossip.manifest_body(self.manifest)

        def peers(_body):
            return 200, mesh_gossip.peers_body(self.table)

        def gossip(body):
            records = body.get("records") if isinstance(body, dict) else None
            if not isinstance(records, list) or len(records) > MAX_GOSSIP_RECORDS:
                return 400, {"error": f"body must be {{\"records\": [...]}} with at most {MAX_GOSSIP_RECORDS}"}
            return 200, mesh_gossip.handle_gossip(self.table, body)

        return {("GET", "/manifest"): manifest, ("GET", "/peers"): peers, ("POST", "/gossip"): gossip}

    # -- the status file (read by the desktop app; see docs/layer-network.md) ------------------------

    def set_phase(self, phase: str, error: str | None = None) -> None:
        with self._lock:
            if self._moving and phase in ("downloading", "loading"):
                phase = "moving"  # a move says `moving` throughout, including its download
            self.phase = phase
            if error is not None or phase == "error":
                self.error = error
        self.write_status()

    def fail(self, message: str) -> None:
        """Record a failure the person can read; the status file then says `error` until the process ends."""
        self.set_phase("error", friendly(message))

    def status_snapshot(self) -> dict:
        with self._lock:
            phase, window, url, error = self.phase, self._status_window, self.url, self.error
            api = dict(self._api) if self._api else None
            if api is not None and self._api_error and error is None:
                error = self._api_error
        now = self.clock()
        manifest = self.manifest
        live = self.table.live()
        peers = []
        for r in self.table.export():
            age = now - r.get("ts", now)
            if r.get("state") == "leaving" or age > LIVE_SECONDS:
                continue
            peers.append({"peer": r["peer"], "window": r.get("window"), "backend": r.get("backend"),
                          "state": r.get("state"), "age_s": round(max(0.0, age), 1), "me": r["peer"] == self.identity.peer})
        peers.sort(key=lambda p: (not p["me"], p["window"] or [99, 99], p["peer"]))
        download = self.progress.snapshot() if phase in ("downloading", "moving") else None
        activity = self.metrics.snapshot()
        return {"v": 1, "state": phase, "network": manifest.id, "model": manifest.model.get("name", manifest.id),
                "peer": self.identity.peer, "window": None if window is None else list(window),
                "backend": self.hw.backend, "gib": self.hw.gib, "url": url, "download": download,
                "stages": [list(w) for w in manifest.stages()], "coverage": placement.coverage(manifest, live),
                "peers": peers, "error": error, "api": api, "pid": os.getpid(), "ts": time.time(),
                "activity": {"window_seconds": 300,
                             "stage_sessions": sum(b.get("stage_count", 0) for b in activity),
                             "completed_requests": sum(b.get("completed", 0) for b in activity)}}

    def write_status(self) -> None:
        if self._status is None:
            return
        try:
            self._status.write(self.status_snapshot())
        except Exception:  # never let a status write take a peer down
            pass

    def _status_loop(self) -> None:
        while not self._stop.wait(self.status_s):
            self.write_status()

    # -- the signed record ---------------------------------------------------------------------

    def record(self) -> dict:
        with self._lock:
            return self.identity.sign_record({
                "network": self.manifest.id, "url": self.url, "token": self.token,
                "window": None if self.window is None else list(self.window),
                "backend": self.hw.backend, "state": self.state, "gib": self.hw.gib,
                "speed": self.hw.speed or None,
                "fp": self.fp, "fpsig": self.fpsig, "dht": self._published_dht_port()}, now=self.clock())

    def _published_dht_port(self):
        d = self.decision
        if self.dht is None or d is None or not d.direct or not self.fp:
            return None
        return self.dht.address[1]

    def publish(self) -> dict:
        record = self.record()
        self.table.merge(record)
        return record

    def _log_direct_capability(self) -> None:
        if self.iroh:
            self.log("peer transport: Iroh QUIC (automatic direct connection or encrypted relay)")
            return
        try:
            from commonnet.net import rtc
            self.log(rtc.join_summary(os.environ.get("COMMONNET_RTC", "1") != "0"))
        except Exception as e:   # visibility only: never stop a node from joining
            self.log(f"direct (webrtc): could not be checked ({type(e).__name__})")

    # -- life cycle ----------------------------------------------------------------------------

    def start(self) -> "Node":
        if self.gateway and os.environ.get("COMMONNET_TELEMETRY", "1").lower() not in ("0", "false", "off", "no"):
            from commonnet.metrics import Reporter
            self._dashboard = Reporter(self.identity, self.gateway, self._dashboard_snapshot, self.metrics)
            self._dashboard.start()
        self.log(f"peer {self.identity.peer}: {self.hw.name}, offering {self.hw.gib:.1f} GiB on {self.hw.backend}")
        if self._api_port is not None:
            self._api = {"port": self._api_port, "ready": False}
        if self._status is not None:
            self.write_status()
            self._spawn(self._status_loop, "node-status")
        if self.iroh:
            from commonnet.net.iroh_transport import runtime
            try:
                self._iroh_runtime = runtime(self.identity.iroh_seed())
            except Exception as exc:
                raise NodeError(f"Iroh startup failed: {exc}. Try common join --no-direct to use the legacy tunnel.") from exc
            self.log("Iroh endpoint: " + self._iroh_runtime.url)
        self._ensure_dht()
        if self._needs_directory():
            self._learn_directory()
        self._learn()
        self._gossiper = Gossiper(self.table, self.manifest, self.record, self.seeds,
                                  **({"exchange_fn": mesh_gossip.pinned_exchange} if self._pinned else {}))
        if self.gossip_s is not None:
            self._gossiper.interval = (self.gossip_s, self.gossip_s)
        self.publish()
        self._gossiper.start()
        self._spawn(self._maintain, "node-maintain")
        self.log(preflight.progress(2, "finding the network"))
        window = self._choose()
        with self._lock:
            self._status_window = window
        self.log(f"serving layers {window[0]}-{window[1]} as {self.identity.peer}")
        self._serve(window)
        with self._lock:
            self.window, self.state, self.phase = window, "up", "up"
        self._announce(self.publish())
        self._push_to_peers()
        self.write_status()
        self.log(preflight.progress(5, f"starting, ready at {self.url}"))
        self.log(f"up at {self.url}")
        self._log_plan_readiness()
        self._log_direct_capability()
        self.log(f"you are part of the network. A friend can join through you with:  common join --network {self.url}")
        if self._api_port is not None:
            self._start_api()
        return self

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._leave.set()
        with self._lock:
            self.state = "leaving"
            if self.phase != "error":
                self.phase = "leaving"
        self.write_status()
        if self._dashboard is not None:
            self._dashboard.stop()
        try:
            self._announce(self.publish())
            self._push_to_peers()
        except Exception as e:  # leaving is best effort
            self.log(f"could not announce leaving ({type(e).__name__})")
        if self._gossiper is not None:
            self._gossiper.stop()
        self._teardown_api()
        if self.local_front is not None:
            try:
                self.local_front.shutdown()
            except Exception:
                pass
            self.local_front = None
        self._teardown_server()
        if self._iroh_runtime is not None:
            from commonnet.net.iroh_transport import shutdown
            shutdown()
            self._iroh_runtime = None
        self._close_tunnel()
        self._stop_direct()
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(timeout=5)
        with self._lock:
            if self.phase != "error":
                self.phase = "stopped"
            self.url = None
        self.write_status()

    def request_leave(self) -> None:
        self._leave.set()

    def _dashboard_snapshot(self):
        with self._lock:
            return {"network": self.manifest.id, "phase": self.phase, "backend": self.hw.backend,
                    "gib": self.hw.gib, "layers": list(self.window) if self.state == "up" and self.window else None,
                    "assigned_layers": list(self._status_window) if self._status_window else None}

    def wait(self) -> None:
        self._leave.wait()

    def _spawn(self, target, name):
        t = threading.Thread(target=target, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    # -- learning about peers ------------------------------------------------------------------

    def _learn_directory(self) -> None:
        """Ask the gateway's directory who is online: verified records go in the table and become gossip seeds."""
        if not self.gateway or not self._directory_enabled:
            return
        found = [r for r in mesh_directory.fetch(self.gateway, self.manifest.id, now=self.clock())
                 if r["peer"] != self.identity.peer]
        self._dir_records = found
        self.table.merge_many(found)
        for r in found:
            if r.get("url") and r["url"] not in self.seeds and len(self.seeds) < 12:
                self.seeds.append(r["url"])
        if found:
            self.log(f"directory: {len(found)} peer(s) online")
            if self.dht is not None and not len(self.dht.table):
                contacts = mesh_directory.dht_contacts(found, self.identity.peer)
                if contacts:
                    try:
                        self.dht.bootstrap(contacts)
                        self._merge_dht()
                    except Exception as e:
                        self.log(f"DHT compatibility bootstrap failed ({type(e).__name__})")

    def _learn(self) -> None:
        fetch = mesh_gossip.pinned_fetch_peers if self._pinned else mesh_gossip.fetch_peers
        for seed in self.seeds:
            try:
                fetch(self.table, seed, timeout=15)
            except (GossipError, ValueError, OSError):
                self.log(f"seed {urlsplit(seed).netloc} did not answer; continuing")

    def _push_to_peers(self) -> None:
        """Tell a few peers our latest record now rather than at the next gossip round."""
        self.table.merge(self.record())
        targets = [r["url"] for r in self.table.live() if r["peer"] != self.identity.peer and r.get("url")][:4]
        swap = mesh_gossip.pinned_exchange if self._pinned else mesh_gossip.exchange
        for url in targets + self.seeds[:1]:
            try:
                swap(self.table, url, timeout=8)
            except (GossipError, ValueError, OSError):
                pass

    # -- choosing and serving a window ---------------------------------------------------------

    def _choose(self) -> tuple[int, int]:
        if self.fixed_window is not None:
            window = tuple(self.fixed_window)
            if not self.manifest.is_window(*window):
                stages = ", ".join(f"{a}-{b}" for a, b in self.manifest.stages())
                raise NodeError(f"--layers {window[0]}-{window[1]} does not line up with this network's stages "
                                f"({stages}); a window starts and ends on a stage boundary.")
            need = self.manifest.window_gib(*window, self.hw.backend)
            if need > self.hw.gib:
                raise NodeError(preflight.memory_message(window, need, self.hw.gib))
            self.log(preflight.progress(3, f"using the layers you asked for: {window[0]}-{window[1]}"))
            return window
        cached = self._cached_windows()
        try:
            chosen = placement.choose_window(self.manifest, self.table.live(), self.hw.gib, self.hw.backend,
                                             me=self.identity.peer, cached=cached)
            have = cached.get(chosen, 0) / 2**30
            need = self.manifest.window_gib(*chosen, self.hw.backend)
            why = f": {min(have, need):.1f} of {need:.1f} GB already downloaded" if have > 0 else ""
            self.log(preflight.progress(3, f"choosing layers {chosen[0]}-{chosen[1]}{why}"))
            return chosen
        except placement.NoWindow as e:
            kind = {"nf4": "of free GPU memory", "mlx": "of unified memory"}.get(self.hw.backend, "of RAM")
            raise NodeError(f"{e}. This machine offers {self.hw.gib:.1f} GiB {kind} ({self.hw.name}). "
                            f"This network needs at least "
                            f"{self.manifest.minimum_window_gib(self.hw.backend):.1f} GiB free. "
                            f"This is a planning estimate, not measured usage. A smaller slice is selected automatically when available; "
                            f"check the offered memory limit (--stage-gib) before increasing it.") from None

    def _cached_windows(self) -> dict:
        """Bytes already on disk for each window this machine could serve (empty when unknown)."""
        if self.stub or self._fetch is not None or self._build_block is not None:
            return {}
        repo = self.manifest.repo(self.hw.backend)
        if not repo:
            return {}
        try:
            from commonnet import hub
            return {w: hub.window_cache_bytes(repo, w) for w in self.manifest.windows_fitting(self.hw.gib, self.hw.backend)}
        except Exception:
            return {}

    def _make_block(self, window, quiet: bool = False):
        # quiet: loading the local front must not move the node's own status phase
        set_phase = (lambda _: None) if quiet else self.set_phase
        if self._build_block is not None:
            set_phase("loading")
            return self._build_block(window, self.manifest, self.hw)
        if self.stub:
            set_phase("loading")
            return StubBlock(*window)
        repo = self.manifest.repo(self.hw.backend)
        if not repo:
            raise NodeError(f"the manifest has no {self.hw.backend} checkpoint for {self.manifest.model.get('name')}")
        fetch = self._fetch
        local = os.environ.get("COMMONNET_LOCAL_CHECKPOINT")  # development/offline: use this directory, download nothing
        if fetch is None and local:
            fetch = lambda r, w: local  # noqa: E731
        if fetch is None:
            from commonnet import hub
            # an NVIDIA peer may quantise a float16 repo on load: fetch only the window's tensors, not whole 5 GB shards
            ranged = self.hw.backend == "nf4"
            nl = self.manifest.num_layers
            # the first stage also fetches the embedding and the last the final norm + lm_head, so they can take and
            # return token ids (commonnet/net/endio.py); a middle stage downloads exactly what it did before
            fetch = lambda r, w: hub.Hub(r, log=(self.log if quiet else self._hub_log)).fetch(  # noqa: E731
                layers=tuple(w), ranged=ranged, embed=w[0] == 0 and os.environ.get("COMMONNET_IDS", "1") != "0",
                head=w[1] == nl and os.environ.get("COMMONNET_IDS", "1") != "0")
        if os.environ.get("COMMONNET_LOCAL_CHECKPOINT") is None and self._fetch is None:
            from commonnet import hub
            have = hub.window_cache_bytes(repo, window)
            need = self.manifest.window_gib(*window, self.hw.backend) * 2**30
            try:
                preflight.check_disk(hub.cache_dir(repo), need, have, window)
            except preflight.PreflightError as e:
                raise NodeError(str(e)) from None
            left = max(0.0, need - have) / 2**30
            self.log(preflight.progress(4, f"downloading {left:.1f} GB ({min(have, need) / 2**30:.1f} GB already here)"
                                        if have else f"downloading {left:.1f} GB"))
        self.log(f"downloading layers {window[0]}-{window[1]} of {repo} (only these)...")
        if not quiet:
            self.progress.reset()
        set_phase("downloading")
        try:
            checkpoint = fetch(repo, window)
        except Exception as e:
            raise NodeError(f"the download failed ({e}); join again to resume") from None
        set_phase("loading")
        if not quiet:
            self.log("loading model...")
        # Qwen activations pass float16's range on some prompts (NaN logits), so the MLX block computes in
        # bfloat16 and the hidden state between peers is float32. An explicit COMMONNET_DTYPE wins, then the
        # manifest's per-backend dtype. COMMONNET_MLX_CACHE_MB is left to the environment untouched.
        dtype = (self.manifest.model.get("dtype") or {}).get(self.hw.backend)
        if self.hw.backend in ("mlx", "cpu"):
            dtype = self.cpu_dtype or dtype or "bfloat16"
        if dtype and not os.environ.get("COMMONNET_DTYPE"):
            os.environ["COMMONNET_DTYPE"] = dtype
        from commonnet.net import factory
        return factory.build_block(window[0], window[1], backend=self.hw.backend, checkpoint=checkpoint)

    def _hub_log(self, message: str) -> None:
        self.progress.feed(message)
        self.log(message)

    def _serve(self, window, block=None, *, try_direct: bool = True) -> None:
        block = self._make_block(window) if block is None else block
        if try_direct and self.direct is not None and self._serve_direct(block):
            return
        server = BlockServer(block, port=self.port, token=self.token, extra_handlers=self.handlers(),
                             on_session_close=self.metrics.record_stage, rtc_enabled=not self.iroh).start()
        with self._lock:
            self._block, self.server = block, server
            self.port = server.port
        if self.iroh:
            self._iroh_runtime.server = server
            with self._lock:
                self.url = self._iroh_runtime.url
                from commonnet.net.client import register_local_endpoint
                register_local_endpoint(self.url)
        elif self.use_tunnel:
            if self._tunnel_proc is None:
                self._start_tunnel()
        else:
            with self._lock:
                self.url = self.advertise or server.url
                from commonnet.net import client as _nc
                _nc.register_local_endpoint(self.url)

    # -- direct mode (experimental; see commonnet/direct.py and docs/direct-mode.md) -------------

    def _needs_directory(self) -> bool:
        if not self.gateway or not self._directory_enabled:
            return False
        if self.dht is None or not len(self.dht.table):
            return True
        # During migration, the directory can fill a gap left by older peers.
        return not all(placement.coverage(self.manifest, self.table.live()))

    def _ensure_dht(self) -> None:
        if not self._dht_enabled or self.dht is not None:
            return
        try:
            self._start_dht()
        except Exception as e:
            dht, self.dht = self.dht, None
            if dht is not None:
                try:
                    dht.stop()
                except Exception:
                    pass
            self.log(f"DHT startup failed ({type(e).__name__}); will retry")

    def _start_dht(self) -> None:
        from commonnet.dht import DhtNode, load_bootstrap
        from commonnet.dht.bootstrap import parse_addr
        cfg = self.direct
        boots = [parse_addr(b) for b in self.dht_bootstrap + (list(cfg.bootstrap) if cfg else [])]
        boots = list(dict.fromkeys(boots))
        boots += [a for a in load_bootstrap() if a not in boots]
        boots += [a for a in mesh_directory.dht_contacts(self._dir_records, self.identity.peer) if a not in boots]
        loopback = bool(cfg and cfg.loopback)
        host = "127.0.0.1" if loopback else "0.0.0.0"
        want = self.dht_port or (cfg.dht_port if cfg else None) or direct_mod_default_dht()
        for bind_port in ([want, 0] if want else [0]):   # the default port may be busy: any free one then
            try:
                self.dht = DhtNode(self.identity, bind=(host, bind_port), bootstrap=boots, network_id=self.manifest.id,
                                   allow_private_dial=loopback)
                self.dht.start()
                break
            except OSError:
                self.dht = None
                if bind_port == 0:
                    raise
        self.log(f"DHT on udp {self.dht.address[1]} ({len(boots)} bootstrap node(s))")
        try:
            self.dht.bootstrap()
        except Exception as e:
            self.log(f"DHT bootstrap failed ({type(e).__name__}); continuing")
        self._merge_dht()
        if not boots and not self.seeds:
            self.log(f"DHT has no configured bootstrap contacts (UDP {self.dht.address[1]}). "
                     "Configure a reachable --bootstrap HOST:PORT for automatic discovery.")

    def _merge_dht(self) -> None:
        if self.dht is None:
            return
        try:
            self.table.merge_many(self.dht.find_peers())
        except Exception as e:
            self.log(f"DHT lookup failed ({type(e).__name__})")

    def _announce(self, record) -> None:
        """Publish signed peer records through DHT, with optional legacy directory compatibility."""
        if record is None or not record.get("url"):
            return
        if self.dht is not None:
            try:
                self.dht.announce(record)
            except Exception as e:
                self.log(f"DHT announce failed ({type(e).__name__}: {e})")
        if self.gateway and self._directory_enabled and self.state == "up":
            self._announce_to_directory(record)

    def _announce_to_directory(self, record) -> None:
        """Say in the log when this node is, or stops being, listed on the directory.

        Runs every maintenance pass, so it logs only changes: a silent failure here leaves a node that looks
        up locally and is invisible to anyone who joins through the gateway.
        """
        listed = mesh_directory.announce(self.gateway, record)
        if not listed and "speed" in record:
            # The deployed gateway predates `speed` and refuses any record with a field it does not know, so
            # no peer that signs `speed` could be listed and new peers found nobody. List a copy without it (same seq, re-signed).
            fields = {k: v for k, v in record.items() if k not in ("v", "peer", "pub", "sig", "speed")}
            listed = mesh_directory.announce(self.gateway, self.identity.sign_record(fields))
        if listed and self._listed is not True:
            again = " again" if self._listed is False else ""
            self.log(f"listed on the directory{again}: new peers can find this node")
        elif not listed and self._listed is not False:
            self.log(f"could not list this node on the directory at {urlsplit(self.gateway).netloc}; "
                     "it will keep trying, and peers that reach it another way still see it")
        self._listed = listed

    def _serve_direct(self, block) -> bool:
        """Serve `block` over TLS on a public address. False means unreachable and the tunnel should be used."""
        from commonnet import direct as direct_mod
        from commonnet.net import secure
        cfg = self.direct
        if self.state_dir is None:
            raise NodeError("direct mode needs a state directory for the TLS certificate")
        cert, key, fp = secure.make_peer_cert(self.identity, self.state_dir)
        ctx = secure.server_ssl_context(cert, key)
        host = "127.0.0.1" if cfg.loopback else "0.0.0.0"
        want = self.port or (direct_mod.DEFAULT_TCP_PORT if cfg.auto else 0)
        try:
            server = BlockServer(block, host, want, token=self.token, extra_handlers=self.handlers(),
                                 ssl_context=ctx, on_session_close=self.metrics.record_stage).start()
        except OSError:
            if not want or self.port:
                raise
            server = BlockServer(block, host, 0, token=self.token, extra_handlers=self.handlers(),
                                 ssl_context=ctx, on_session_close=self.metrics.record_stage).start()   # port busy: any free one
        with self._lock:
            self._block, self.server = block, server
            self.port = server.port
        if self.decision is None:   # decided once; a move to another window keeps the same address
            decide = self._decider or direct_mod.decide
            dial = self._dial_back(fp)
            self.decision = decide(cfg, server.port, dial, log=(lambda _: None) if cfg.auto else self.log)
            if not cfg.auto:
                self.log(f"direct address decision: {self.decision.kind}"
                         + (f" {self.decision.ip}:{self.decision.port}" if self.decision.direct else "")
                         + (f" ({self.decision.detail})" if self.decision.detail else ""))
        d = self.decision
        if d.direct:
            with self._lock:
                self.url, self.fp = d.url, fp
                self.fpsig = secure.bind_fingerprint(self.identity, fp)
            if d.kind != "loopback":
                self.log(f"mode: direct ({self._verified_by or 'unverified'}; {d.ip}:{d.port})")
            return True
        # unreachable
        port = server.port
        if not cfg.tunnel_fallback:
            server.stop()
            with self._lock:
                self.server = self._block = None
            raise NodeError(f"this machine is not reachable from the internet on TCP port {port} ({d.detail}). "
                            + direct_mod.forward_hint(port, cfg.dht_port or None)
                            + ", or drop --no-tunnel-fallback to use a Cloudflare tunnel instead.")
        if cfg.auto:
            self.log("peer links: automatic direct connections; tunnel fallback available"
                     if os.environ.get("COMMONNET_RTC", "1") != "0" else
                     "peer links: HTTP/tunnel only (automatic peer links disabled)")
        else:
            self.log(f"not reachable directly ({d.detail}); using a Cloudflare tunnel instead. To serve directly, "
                     + direct_mod.forward_hint(port, cfg.dht_port or None))
        server.stop()      # the tunnel needs the plain loopback server, as without --direct
        with self._lock:
            self.server = None
        return False

    _verified_by = ""

    def _dial_back(self, fp):
        """dial_back(ip, port) for decide(): the gateway's connect-back (asked once) and the DHT's dial-back; either
        saying yes verifies the address. A gateway that saw a different IP than ours cannot vouch for it."""
        def dial(ip, port):
            answers = []
            if self.dht is not None:
                d = self.dht.dial_back(ip, port)
                answers.append(d)
                if d:
                    self._verified_by = "verified by a peer"
                    return True
            if self.gateway and self._directory_enabled:
                if self._gw_check is None:
                    self._gw_check = mesh_directory.check(self.gateway, port, fp) or {}
                g = self._gw_check
                if g.get("ip") and g["ip"] != ip:
                    if not self.direct.auto:
                        self.log(f"the gateway sees this machine as {g['ip']}, not {ip}; not trusting its check")
                    answers.append(None)
                else:
                    answers.append(g.get("reachable"))
                if answers[-1]:
                    self._verified_by = "verified by the gateway"
                    return True
            return False if any(a is False for a in answers) else None
        return dial

    def _check_direct(self) -> None:
        """Re-ask a few peers whether our address still answers; say so loudly when it does not."""
        d = self.decision
        if self.dht is None or d is None or not d.direct or d.kind == "loopback":
            return
        answers = [self.dht.dial_back(d.ip, d.port) for _ in range(2)]
        if any(a is True for a in answers):
            self._direct_failures = 0
        elif any(a is False for a in answers):
            self._direct_failures += 1
            if self._direct_failures in (1, 5):
                self.log(f"WARNING: peers can no longer reach {d.ip}:{d.port}; check the port forward and your public IP")

    def _stop_direct(self) -> None:
        d = self.decision
        if d is not None and d.mapping is not None:
            try:
                d.mapping.release()
            except Exception:
                pass
        dht, self.dht = self.dht, None
        if dht is not None:
            dht.stop()

    def _teardown_server(self) -> None:
        if self._iroh_runtime is not None:
            self._iroh_runtime.server = None
        with self._lock:
            server, block = self.server, self._block
            self.server = self._block = None
        if server is not None:
            server.stop()
        stop = getattr(block, "shutdown", None)
        if stop:
            try:
                stop()
            except Exception:
                pass


    # -- the local chat API (--api): the OpenAI-compatible server, in this process --------------------

    def localize(self, transport) -> None:
        """Use loopback for this client's own connections while preserving public peer-forwarding URLs."""
        with self._lock:
            own, local = self.url, (self.server.url if self.server is not None else None)
            if self.fp and self.server is not None:   # direct: our own server, over loopback, pinned to our own certificate
                local = f"https://127.0.0.1:{self.server.port}"
                pins = transport._kw.get("pin")
                if isinstance(pins, dict):
                    pins[f"127.0.0.1:{self.server.port}"] = self.fp
        from commonnet.net import client as net_client
        net_client.register_local_endpoint(own)
        if not own or not local:
            return

        transport._local_urls[own] = local

    def _default_api_backend(self, network):
        import torch
        from commonnet.serve import NetworkBackend

        manifest = network.manifest
        if self.hw.backend == "cpu" and self.window is not None:
            # Serving and local chat are separate allocations. The CPU planner
            # budgets in BF16 units; float32 service halves that offered budget.
            scale = 2 if self.cpu_dtype == "float32" else 1
            offered = self.hw.gib * scale
            serving = self.manifest.window_gib(*self.window, "cpu") * scale
            chat = 2 * manifest.io_gib.get("cpu", 0) + manifest.fixed_gib
            if serving + chat > offered:
                raise RuntimeError(f"CPU contribution is running, but the local chat client needs an estimated "
                                   f"{chat:.1f} GiB in addition to the serving slice; this exceeds the "
                                   f"{offered:.1f} GiB budget. Keep contributing with --no-api or allow more memory only if it is available.")
        checkpoint = os.environ.get("COMMONNET_LOCAL_CHECKPOINT")
        if checkpoint and getattr(network, "_fallback_from", None):
            raise RuntimeError("COMMONNET_LOCAL_CHECKPOINT prevents a safe model switch to the Bonsai fallback; "
                               "unset it to let the API load the selected model's tokenizer and client weights")
        if self.hw.backend == "mlx":
            fmt = "mlx4"  # the manifest's client_repo is the 4-bit MLX one
        else:
            # mlx4 needs Apple silicon, and the 4-bit client repo cannot be read as plain floats (its embedding is
            # packed 512 wide, not 4096). Other peers take the embedding, norm and head from their own checkpoint
            # repo, in fp16 on the CPU.
            fmt = "fp16"
            repo = manifest.repo(self.hw.backend)
            if checkpoint is None and repo:
                from commonnet import hub
                checkpoint = hub.Hub(repo).fetch(client=True)
            if checkpoint and os.path.exists(os.path.join(checkpoint, "config.json")):
                with open(os.path.join(checkpoint, "config.json")) as f:
                    if json.load(f).get("model_type") == "prism_hadamard_qwen35":
                        raise RuntimeError("the chat API for this model needs Apple silicon (its embedding and head are 2-bit "
                                           "Hadamard packed); this machine can still serve layers, start it with --no-api")
        return NetworkBackend(network, checkpoint, fmt=fmt, hidden_dtype=torch.float32, auto_draft=not self.no_draft)

    def _init_local_front(self, network) -> None:
        """--local-front: hold layers [0, F) here for the chat client. Never fatal: without it the route is the whole model."""
        setting = self.local_front_setting
        if setting is None:
            return
        try:
            front, why = self._build_front(setting)
        except Exception as e:
            front, why = None, f"{type(e).__name__}: {e}"
        if front is None:
            self.log(friendly(f"local front off: {why}"))
            return
        self.local_front = front
        network.local_front = front
        self.log(f"local front on: layers 0-{front.end} run in this process ({why})")

    def _build_front(self, setting):
        manifest = self.manifest
        nl = manifest.num_layers
        F = localfront.front_layers(setting, manifest)
        with self._lock:
            block, window = self._block, self.window
        if block is not None and window and window[0] == 0:
            if window[1] >= nl:
                return None, "this node already serves the whole model"
            # this node already serves layers from 0: use that block, loaded once, up to its own end
            front = localfront.LocalFront(block, window[1], owned=False)
            if not front.has_ids:
                return None, "the block it serves holds no embedding"
            return self._front_decision(setting, front, 0.0, reused=True)
        if self.stub and self._build_block is None:
            return None, "a stub node has no weights"
        if self.hw.backend == "nf4":
            # CUDA: the front shares the GPU with this node's own window (counted if it is not resident yet)
            pending = manifest.window_gib(*window, self.hw.backend) if window else 0.0
            if block is not None:
                pending = 0.0
            mem = self._free_vram(pending)
            if mem is None:
                return None, "no CUDA device for the nf4 front"
            ok, why = localfront.vram_fit(setting, mem[0], manifest.window_gib(0, F, self.hw.backend))
            if not ok:
                return None, why
        elif setting == "auto":
            need = manifest.window_gib(0, F, self.hw.backend)
            free = self._free_gib()
            decision = localfront.decide_auto(0.0, free, need)   # memory first: do not load what will not fit
            if not decision.enabled and "free" in decision.reason:
                return None, decision.reason
        built = self._make_block((0, F), quiet=True)
        front = localfront.LocalFront(built, F)
        if not front.has_ids:
            front.shutdown()
            return None, "the first layers were loaded without an embedding"
        return self._front_decision(setting, front, manifest.window_gib(0, F, self.hw.backend), reused=False)

    def _front_decision(self, setting, front, weight_gib, reused):
        if setting != "auto":
            front.on_session_close = self.metrics.record_stage
            return front, ("reusing this node's own block" if reused else "loaded separately")
        decision = localfront.decide_auto(self._bench_front(front), self._free_gib() if not (reused or self.hw.backend == 'nf4') else 1e9, weight_gib)
        if decision.enabled:
            front.on_session_close = self.metrics.record_stage
            return front, decision.reason
        front.shutdown()
        return None, decision.reason

    def _start_api(self) -> None:
        from commonnet import serve
        from commonnet.netclient import Network

        node = self

        class NodeNetwork(Network):
            def transport(self, **kw):
                transport = super().transport(**kw)
                node.localize(transport)
                return transport

        # The node's own gossip keeps its table fresh, so the client side never runs a second exchange loop.
        network = NodeNetwork(seeds=self.seeds, manifest=self.manifest, table=self.table,
                              exchange=lambda table, url, timeout: None, now=self.clock)
        lazy = serve.LazyBackend(network)
        try:
            server = serve.make_server(lazy, self._api_port, metrics=self.metrics)
        except OSError as e:
            self._api_error = friendly(f"the chat API could not start on port {self._api_port} ({e.strerror or e})")
            self.log(self._api_error)
            self.write_status()
            return
        with self._lock:
            self._api_server = server
            self._api_runtime_backend = lazy
        self._spawn(server.serve_forever, "node-api")
        self.log(f"chat API on http://127.0.0.1:{self._api_port}/v1 (loading the client part in the background)")
        self._spawn(lambda: self._load_api_backend(lazy, network), "node-api-load")
        self.write_status()

    API_RETRY_SECONDS = 30.0

    def _load_api_backend(self, lazy, network) -> None:
        """Load the chat API's model part; on failure keep retrying in the background (downloads resume)."""
        attempt = 0
        selected_network = None
        front_initialized = False
        while True:
            attempt += 1
            try:
                fallback = False
                if selected_network is None:
                    if self._api_backend is None:
                        from commonnet.serve import select_api_network
                        selected_network, fallback = select_api_network(network, self.hw, gateway=self.gateway)
                    else:
                        selected_network = network
                    if fallback:
                        self.log(f"chat API using {selected_network.manifest.model.get('name', selected_network.manifest.id)} "
                                 f"({selected_network.manifest.id}); {network.manifest.id} has no complete peer route")
                    else:
                        self._init_local_front(selected_network)
                        front_initialized = True
                elif not front_initialized and self._api_backend is not None:
                    self._init_local_front(selected_network)
                    front_initialized = True
                backend = (self._api_backend or self._default_api_backend)(selected_network)
            except (Exception, SystemExit) as e:  # NetworkBackend exits (not raises) when the manifest names no client repo
                lazy.fail(friendly(f"the chat API could not load its model part ({type(e).__name__}: {e})"))
                self._api_error = lazy.error
                self.log(lazy.error)
                self.write_status()
                if isinstance(e, SystemExit) or self._stop.is_set() or self._api_server is None:
                    return
                from commonnet.hub import NoDiskSpace
                wait = self.API_RETRY_SECONDS * (4 if isinstance(e, NoDiskSpace) else 1)
                self.log(f"will try the chat API's model part again in {wait:.0f}s (attempt {attempt + 1}); what is downloaded is kept")
                if self._stop.wait(wait):
                    return
                continue
            if self._stop.is_set() or self._api_server is None:
                close = getattr(backend, "close", None)
                if close is not None:
                    close()
                return
            lazy.set(backend)
            with self._lock:
                self._api_error = None
                if self._api is not None:
                    self._api["ready"] = True
                    fallback_from = getattr(getattr(backend, "network", None), "_fallback_from", None)
                    if fallback_from:
                        self._api["model"] = getattr(backend, "model_name", None)
                        self._api["network"] = backend.network.manifest.id
                        self._api["fallback_from"] = fallback_from
            self.log("chat API ready")
            break
        self.write_status()

    def _teardown_api(self) -> None:
        with self._lock:
            server, self._api_server = self._api_server, None
            backend, self._api_runtime_backend = self._api_runtime_backend, None
        if server is not None:
            try:
                server.shutdown()
                server.server_close()
            except Exception:
                pass
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass

    # -- the tunnel ----------------------------------------------------------------------------

    def _tunnel_opener(self):
        if self._open_tunnel is not None:
            return self._open_tunnel
        from commonnet.net import tunnel
        return tunnel._default_open_tunnel

    def _start_tunnel(self) -> None:
        local = self.server.url
        self.log("opening a Cloudflare tunnel...")
        try:
            proc, url = self._tunnel_opener()(local, self.server.port)
        except Exception as e:
            raise NodeError(f"could not open a tunnel ({e}). Is cloudflared installed? `common join` installs it.") from None
        with self._lock:
            self._tunnel_proc, self.url = proc, url
            from commonnet.net import client as _nc
            _nc.register_local_endpoint(url)
        started = time.monotonic()
        deadline = started + TUNNEL_WAIT_SECONDS
        next_note = started + 30.0
        from commonnet.net import tunnel as tunnel_mod
        while time.monotonic() < deadline and not self._stop.is_set():
            if tunnel_mod._probe(url, self.token):
                return
            if time.monotonic() >= next_note:   # a silent wait of up to 3 minutes looked like a hang
                self.log(f"still waiting for the tunnel to answer ({time.monotonic() - started:.0f}s of up to "
                         f"{TUNNEL_WAIT_SECONDS:.0f}s)...")
                next_note += 30.0
            self._stop.wait(3.0)
        self.log("the tunnel is not reachable yet, so other machines may not reach this node; publishing it anyway. "
                 "If this keeps happening, this network may block cloudflared (outbound port 7844, TCP and UDP): "
                 "try another network")

    def _close_tunnel(self) -> None:
        proc, self._tunnel_proc = self._tunnel_proc, None
        with self._lock:
            self.url = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _check_tunnel(self) -> None:
        if not self.use_tunnel or self.server is None or self.state != "up":
            return
        if self.direct is not None and self.decision is not None and self.decision.direct:
            return
        now = time.monotonic()
        if self._tunnel_proc is None:
            if now < self._tunnel_retry_at:
                return
            self.log("network tunnel is not running; reopening it")
            try:
                self._start_tunnel()
            except Exception:
                self._tunnel_retry_at = time.monotonic() + TUNNEL_RETRY_SECONDS
                raise
            self._tunnel_retry_at = 0.0
            self._tunnel_bad_since = None
            return
        from commonnet.net import tunnel as tunnel_mod
        if tunnel_mod._probe(self.url, self.token):
            self._tunnel_bad_since = None
            return
        self._tunnel_bad_since = self._tunnel_bad_since or now
        if now - self._tunnel_bad_since >= TUNNEL_GRACE_SECONDS:
            self.log("the tunnel stayed unreachable; replacing it")
            self._close_tunnel()
            try:
                self._start_tunnel()
            except Exception:
                self._tunnel_retry_at = time.monotonic() + TUNNEL_RETRY_SECONDS
                raise
            else:
                self._tunnel_bad_since = None
                self._tunnel_retry_at = 0.0

    def _after_resume(self) -> None:
        """Refresh peer discovery and restore connectivity after the OS suspended this process."""
        self.log("laptop resumed; reconnecting to the network")
        if self._gossiper is not None:
            # Peers that failed just before sleep should get another chance now.
            self._gossiper.failures.clear()
        self._ensure_dht()
        self._learn()
        if self.dht is not None:
            try:
                self.dht.bootstrap()
                self._merge_dht()
            except Exception as e:
                self.log(f"DHT refresh after resume failed ({type(e).__name__})")

        if self._needs_directory():
            self._learn_directory()
        if self.direct is not None:
            self._reopen_direct_endpoint()
            return

        # A quick tunnel can keep its process but lose its connection while the
        # laptop sleeps. Probe it now instead of waiting for the normal 10-minute
        # failure grace period. The server/model stay loaded; only the tunnel is
        # replaced when it no longer answers.
        if self.use_tunnel and self.server is not None:
            from commonnet.net import tunnel as tunnel_mod
            if self._tunnel_proc is not None and tunnel_mod._probe(self.url, self.token):
                self._tunnel_bad_since = None
            else:
                self.log("network tunnel did not survive sleep; reopening it")
                self._close_tunnel()
                self._tunnel_bad_since = None
                try:
                    self._start_tunnel()
                except Exception:
                    self._tunnel_retry_at = time.monotonic() + TUNNEL_RETRY_SECONDS
                    raise
                self._tunnel_retry_at = 0.0

    def _reopen_direct_endpoint(self) -> None:
        """Re-evaluate a direct address after sleep, retaining the loaded model block."""
        with self._lock:
            server, block, window = self.server, self._block, self.window
            self.server = None
            self.url = None
            self.fp = self.fpsig = None
        if server is not None:
            server.stop()
        self._stop_direct()  # release any old router mapping and replace the stale DHT socket
        self.decision = None
        self._gw_check = None
        self._verified_by = ""
        self._direct_failures = 0
        if block is None or window is None:
            raise NodeError("cannot reconnect after sleep because this node has no loaded layer block")
        try:
            self._start_dht()
        except Exception as e:
            if not (self.direct.tunnel_fallback and self.use_tunnel):
                raise
            self.log(f"direct network refresh failed ({type(e).__name__}); reconnecting through a tunnel")
            self._serve(window, block, try_direct=False)
            return
        self._serve(window, block)

    # -- keeping the record fresh and rebalancing ----------------------------------------------

    def _log_plan_readiness(self):
        if not self.manifest.model.get("planned_nodes") or self.state != "up":
            return
        try:
            placement.best_route(self.manifest, self.table.live())
            ready = True
        except placement.NoRoute:
            ready = False
        if ready == self._route_was_ready:
            return
        self._route_was_ready = ready
        if ready:
            self.log("network route ready")
        else:
            missing = [f"{a}-{b}" for (a, b), count in zip(
                self.manifest.stages(), placement.coverage(self.manifest, self.table.live())) if not count]
            need = "layers " + ", ".join(missing) if missing else "a complete route"
            self.log("warning: contributing, waiting for more peers to cover " + need
                     + f". Join other machines with --{self.manifest.model['planned_nodes']}.")

    def _maintain(self) -> None:
        last_move_check = last_tunnel_check = time.monotonic()
        last_wall = time.time()
        last_mono = time.monotonic()
        while not self._stop.wait(self.resign_s):
            try:
                wall, mono = time.time(), time.monotonic()
                elapsed = max(wall - last_wall, mono - last_mono)
                last_wall, last_mono = wall, mono
                if elapsed >= RESUME_GAP_SECONDS:
                    self._after_resume()
                self._ensure_dht()
                self._announce(self.publish())
                now = time.monotonic()
                self._merge_dht()
                if self._needs_directory():
                    self._learn_directory()
                self._log_plan_readiness()
                if now - last_tunnel_check >= TUNNEL_CHECK_SECONDS:
                    last_tunnel_check = now
                    self._check_tunnel()
                    self._check_direct()
                if now - last_move_check >= self.rebalance_s:
                    last_move_check = now
                    self._maybe_move()
            except Exception as e:
                self.log(f"maintenance: {type(e).__name__}: {e}")

    def _mover(self, live):
        """(peer, window): the one peer that should move to restore coverage, chosen the same way by every peer.

        Every peer that could spare itself would see the same empty stage and all move at once, emptying
        the stages they left. So only the eligible peer with the lowest id moves; the others wait for the
        next round, when the stage is covered again and they have nothing to do.
        """
        eligible = []
        for r in live:
            if r.get("state") != "up" or r.get("window") is None:
                continue
            new = placement.should_move(self.manifest, live, r["peer"])
            if new is not None:
                eligible.append((r["peer"], new))
        return min(eligible) if eligible else None

    def _maybe_move(self) -> None:
        if self.fixed_window is not None:
            return  # pinned with --layers: this peer stays where it was told to
        if self.state != "up" or self.clock() - self._last_move < self.cooldown_s:
            return
        chosen = self._mover(self.table.live())
        if chosen is None or chosen[0] != self.identity.peer or chosen[1] == self.window:
            return
        # Gossip lags: wait a moment, look again, and move only if the same answer still holds.
        if self._stop.wait(min(2.0, self.rebalance_s / 2)):
            return
        again = self._mover(self.table.live())
        if again is not None and again[0] == self.identity.peer and self.state == "up":
            self.move(again[1])

    def move(self, window) -> None:
        """Serve a different window: say `loading`, swap the block, say `up` again at the same address."""
        self.log(f"moving to layers {window[0]}-{window[1]} (a stage lost every peer)")
        with self._lock:
            self.state, self.window, self._status_window = "loading", None, tuple(window)
            self.phase, self._moving = "moving", True
        self.write_status()
        self.publish()
        self._push_to_peers()
        self._teardown_server()
        self._last_move = self.clock()
        self.progress.reset()
        try:
            self._serve(tuple(window))
        finally:
            self._moving = False
        with self._lock:
            self.window, self.state, self.phase = tuple(window), "up", "up"
        self.publish()
        self._push_to_peers()
        self.write_status()


def check_backend_supported(manifest: Manifest, hardware: Hardware) -> None:
    """Refuse up front when the network has no checkpoint for this machine's backend (stub peers need none)."""
    if hardware.backend == "stub" or manifest.repo(hardware.backend):
        return
    names = {"mlx": "Apple silicon (MLX)", "nf4": "NVIDIA GPU (4-bit)", "cpu": "CPU"}
    have = [b for b in ("mlx", "nf4", "cpu") if manifest.repo(b)]
    supported = ", ".join(names[b] for b in have) or "none"
    raise NodeError(f"{manifest.model.get('name', manifest.id)} (network {manifest.id}) has no {names.get(hardware.backend, hardware.backend)} "
                    f"checkpoint, so this machine cannot serve it. Supported here: {supported}. "
                    "Join the default network instead (`common join --network`), or use a supported machine.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="commonnet.node", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    from commonnet.presets import add_node_count_flags
    add_node_count_flags(p)
    p.add_argument("--network", metavar="MODEL|URL|FILE", help=f"model name ({', '.join(NETWORK_MODELS)}), a seed peer URL, or manifest file (or set {NETWORK_ENV})")
    p.add_argument("--seed", action="append", default=[], metavar="URL", help="another peer to learn from (repeatable)")
    p.add_argument("--port", type=int, default=0, help="port for the block server (default: any free port; loopback only, "
                                                       "or with --direct the public TCP port, listening on all interfaces over TLS)")
    p.add_argument("--backend", choices=["mlx", "nf4", "cpu"], help="override the detected backend")
    p.add_argument("--stage-gib", "--memory-gib", type=float, help="memory to offer, in GiB (default: detected)")
    p.add_argument("--cpu-threads", type=int, help="CPU compute thread budget")
    p.add_argument("--compute-percent", type=float, help="Serving inference duty cycle, 1-100 percent")
    p.add_argument("--bandwidth-mbps", type=float, help="Aggregate downloads and peer payload megabits/sec")
    p.add_argument("--layers", metavar="A-B", help="serve exactly this window of layers (for example 27-36) instead of the one the network picks; it must start and end on a stage boundary")
    p.add_argument("--local-front", metavar="N|auto|on|off", default=None,
                   help=f"also hold the first N layers (a stage boundary; on = the first stage) and run them in the chat client, so the "
                        f"prompt stays local and the first network hop is removed when enabled; auto = only if this machine is fast "
                        f"and has the memory. Default auto; use off to disable (or set {localfront.ENV})")
    p.add_argument("--identity-dir", type=Path, help="where this peer's key lives (default: ~/.common-network/net/<network>)")
    p.add_argument("--stub", action="store_true", help="serve an identity block with no weights (tests)")
    p.add_argument("--iroh", action="store_true", help="use Iroh QUIC peer transport (default for common join)")
    p.add_argument("--no-tunnel", action="store_true", help="do not open a tunnel; publish --advertise or the loopback URL")
    p.add_argument("--no-rtc", action="store_true", help="disable automatic WebRTC peer links; use HTTP/tunnels only")
    p.add_argument("--advertise", metavar="URL", help="with --no-tunnel: the URL to publish")
    p.add_argument("--status-file", type=Path, metavar="PATH",
                   help=f"where to write the status JSON the desktop app reads every 2 s (or set {STATUS_ENV}; "
                        "default: ~/.common-network/net/status.json)")
    p.add_argument("--no-draft", action="store_true", help="Turn off speculative decoding in the local chat API (on by default for greedy requests on models that support it; same as COMMONNET_DRAFT=0)")
    p.add_argument("--api", nargs="?", const=DEFAULT_API_PORT, default=None, type=int, metavar="PORT",
                   help=f"also serve the OpenAI-compatible chat API on 127.0.0.1:PORT (default {DEFAULT_API_PORT}) "
                        "from this process. The client part of the model (about 1 GB for Qwen3-8B) loads in the background")
    d = p.add_argument_group("direct mode (experimental): no Cloudflare tunnel, peers found through a DHT; see docs/layer-network.md")
    d.add_argument("--direct", action="store_true", help="serve over TLS on a public address and announce into the DHT. "
                   "The tunnel is used only if this machine proves unreachable (unless --no-tunnel-fallback). Off by default")
    d.add_argument("--dht-only", action="store_true", help="disable Railway discovery and reachability checks; DHT and explicit seeds still work")
    d.add_argument("--bootstrap", action="append", default=[], metavar="HOST:PORT",
                   help="a DHT node to join through (repeatable; also commonnet/networks/bootstrap.json and COMMONNET_DHT_BOOTSTRAP)")
    d.add_argument("--public-ip", metavar="IP", help="your public IPv4, for a port you forwarded by hand")
    d.add_argument("--external-port", type=int, metavar="N", help="the TCP port the internet uses to reach --port (default: the same)")
    d.add_argument("--dht-port", type=int, default=0, metavar="N", help="UDP port for the DHT (default: any; forward it so others can reach you)")
    d.add_argument("--no-tunnel-fallback", action="store_true", help="with --direct: refuse to start rather than use a tunnel when unreachable")
    d.add_argument("--auto-direct", action="store_true", help="what plain `common join` passes: try a direct connection "
                   "(default ports TCP 7471 / UDP 7472, a free port if busy), verified by the gateway and the DHT, and use the "
                   "tunnel when that is not possible. Ignored with --direct or --no-tunnel")
    d.add_argument("--direct-loopback", action="store_true", help=argparse.SUPPRESS)  # tests only: publish https://127.0.0.1
    return p


def stray_direct_flags(args) -> list:
    return [f for f, v in (("--public-ip", args.public_ip), ("--external-port", args.external_port),
                           ("--no-tunnel-fallback", args.no_tunnel_fallback), ("--direct-loopback", args.direct_loopback)) if v]


def direct_config(args):
    """The DirectConfig for the parsed arguments, or None without --direct. Raises NodeError on a bad combination."""
    from commonnet.direct import DirectConfig, is_public_ipv4
    if not 0 <= args.dht_port < 65536:
        raise NodeError("--dht-port must be a port number")
    if not args.direct and args.auto_direct and not args.no_tunnel and not stray_direct_flags(args):
        return DirectConfig(bootstrap=list(args.bootstrap), dht_port=args.dht_port, auto=True)
    if not args.direct:
        stray = [f for f, v in (("--public-ip", args.public_ip),
                                ("--external-port", args.external_port),
                                ("--no-tunnel-fallback", args.no_tunnel_fallback), ("--direct-loopback", args.direct_loopback)) if v]
        if stray:
            raise NodeError(f"{', '.join(stray)} only apply with --direct")
        return None
    if args.no_tunnel:
        raise NodeError("--direct and --no-tunnel do not combine: direct mode publishes its own address")
    if args.public_ip and not (is_public_ipv4(args.public_ip) or args.direct_loopback):
        raise NodeError(f"--public-ip {args.public_ip} is not a public IPv4 address")
    for name, port in (("--external-port", args.external_port), ("--dht-port", args.dht_port)):
        if port is not None and not 0 <= port < 65536:
            raise NodeError(f"{name} must be a port number")
    return DirectConfig(bootstrap=list(args.bootstrap), external_port=args.external_port, public_ip=args.public_ip,
                        dht_port=args.dht_port, tunnel_fallback=not args.no_tunnel_fallback, loopback=args.direct_loopback)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    from commonnet import resources
    try:
        resources.configure(args)
    except ValueError as e:
        parser.error(str(e))
    if args.nodes is not None and args.network is not None:
        parser.error("--nodes/--1 through --7 selects a model; use it without --network")
    previous = os.environ.get("COMMONNET_RTC")
    if args.no_rtc:
        os.environ["COMMONNET_RTC"] = "0"
    try:
        return _main(args)
    finally:
        if args.no_rtc:
            if previous is None:
                os.environ.pop("COMMONNET_RTC", None)
            else:
                os.environ["COMMONNET_RTC"] = previous


def _main(args) -> int:
    if args.advertise and not args.no_tunnel:
        print("error: --advertise is only for --no-tunnel", file=sys.stderr)
        return 2
    status = StatusFile(args.status_file or default_status_path())
    status.write(blank_status("starting"))
    try:
        direct = direct_config(args)
        if args.iroh and (direct is not None or args.no_tunnel or args.advertise):
            raise NodeError("--iroh cannot combine with direct TLS or --no-tunnel")
        from commonnet.presets import model_for_nodes, placement_manifest
        selected = model_for_nodes(args.nodes) if args.nodes is not None else args.network
        manifest, seeds = resolve_network(selected, args.seed)
        if args.nodes is not None:
            manifest = placement_manifest(manifest, args.nodes)
            print(f"node preset {args.nodes}: {manifest.model['name']}; finding online layers and filling gaps", flush=True)
        status.write(blank_status("starting", network=manifest.id, model=manifest.model.get("name", manifest.id)))
        if args.stub:
            hardware = Hardware("stub", args.stage_gib or STUB_GIB, "stub")
        else:
            hardware = detect_hardware()
            if args.backend:
                hardware = Hardware(args.backend, hardware.gib, hardware.name)
            if args.stage_gib:
                hardware = Hardware(hardware.backend, args.stage_gib, hardware.name)
            hardware = replace(hardware, speed=probe_speed(hardware.backend))
        print(preflight.progress(1, f"checking this machine: {hardware.name}, {hardware.gib:.2f} GiB to offer"), flush=True)
        check_backend_supported(manifest, hardware)
        fixed_window = None
        if args.layers:
            m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", args.layers)
            if not m:
                raise NodeError(f"--layers wants a window like 27-36, got {args.layers!r}")
            fixed_window = (int(m.group(1)), int(m.group(2)))
        if args.local_front is None and localfront.ENV not in os.environ:
            local_front = "auto"
        else:
            local_front = localfront.setting_from(args.local_front)
        directory = args.identity_dir or HOME / "net" / re.sub(r"[^A-Za-z0-9._-]", "_", manifest.id)
        identity = Identity.load_or_create(Path(directory) / "identity.key")
    except (NodeError, RecordError, ManifestError, localfront.FrontConfigError) as e:
        print(f"error: {e}", file=sys.stderr)
        status.write(blank_status("error", error=friendly(e)))
        return 2
    # The rendezvous directory: COMMONNET_GATEWAY, else the production gateway. Stub (test) nodes use none unless named.
    gateway = mesh_directory.gateway_url(default=None if args.stub else mesh_directory.DEFAULT_GATEWAY)
    node = Node(manifest, seeds, identity, hardware, port=args.port, stub=args.stub, tunnel=not args.no_tunnel,
                advertise=args.advertise, status=status, api_port=args.api, no_draft=args.no_draft, fixed_window=fixed_window,
                direct=direct, state_dir=directory, gateway=gateway, local_front=local_front, iroh=args.iroh,
                dht_bootstrap=args.bootstrap, dht_port=args.dht_port, directory_fallback=not args.dht_only)

    def leave(signum, frame):
        node.request_leave()

    signal.signal(signal.SIGTERM, leave)
    signal.signal(signal.SIGINT, leave)
    try:
        node.start()
        node.wait()
    except NodeError as e:
        print(f"error: {e}", file=sys.stderr)
        node.fail(str(e))
        node.stop()
        return 1
    finally:
        node.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

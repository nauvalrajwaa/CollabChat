"""Detached, progress-reporting Python jobs on a Colab VM, plus the scripts CollabChat runs there.

Long work (downloads, staging, engine install) must not run inside the notebook kernel: it would
block every other kernel call (telemetry, logs, cancel) until it finished. Jobs therefore run as
separate processes that print one JSON object per line, which we poll.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Literal

from collabchat_backend.colab_bridge import ColabBridgeError, colab_bridge
from collabchat_backend.drive_layout import (
    APP_FOLDER,
    DRIVE_ROOT,
    ENGINES_FOLDER,
    GUIDE,
    OLD_ENGINES_FOLDER,
)

JOB_DIR = "/tmp/collabchat_jobs"
WORK_DIR = "/content"
_MAX_FAILED_POLLS = 8
_START_ATTEMPTS = 3

ProgressHandler = Callable[[dict[str, Any]], Awaitable[None]]

# A finished child of the kernel stays in /proc as a zombie, so existence alone is not liveness.
PROCESS_HELPERS = """
import os, signal, time

def cc_alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except (OSError, IndexError):
        return False

def cc_read_pid(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None

def cc_kill(path, grace=6.0):
    pid = cc_read_pid(path)
    if pid is None:
        return
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 2.0)):
        if not cc_alive(pid):
            break
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError):
            break
        end = time.monotonic() + wait
        while cc_alive(pid) and time.monotonic() < end:
            time.sleep(0.2)
    try:
        os.unlink(path)
    except OSError:
        pass
"""

_SCRIPT_PRELUDE = '''
import json, os, signal, sys, time, threading, traceback, urllib.request

# Turn a cancel into an exception so partial files are cleaned up.
signal.signal(signal.SIGTERM, lambda *_: sys.exit("cancelled"))

def emit(type_, **fields):
    print(json.dumps({"type": type_, **fields}), flush=True)

class Meter:
    """Turns an absolute byte counter into throttled progress events."""
    def __init__(self, phase, total, base_pct=0.0, span=100.0):
        self.phase, self.total, self.base, self.span = phase, total, base_pct, span
        self.prev = 0
        self.prev_t = time.monotonic()
    def report(self, done, force=False):
        now = time.monotonic()
        dt = now - self.prev_t
        if dt < 1.0 and not force:
            return
        # Too short to measure, as with files that were there already.
        speed = max(0.0, (done - self.prev) / 1048576 / dt) if dt >= 0.5 else 0.0
        frac = min(1.0, done / self.total) if self.total else 0.0
        emit("progress", phase=self.phase, done=done, total=self.total,
             pct=round(self.base + self.span * frac, 1), speed_mbps=round(speed, 1))
        self.prev, self.prev_t = done, now

def copy_file(src, dst, on_bytes):
    """Copy through a .part file so an interrupted copy never looks like a complete model."""
    size = os.path.getsize(src)
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        on_bytes(size)
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + ".part"
    try:
        with open(src, "rb") as fi, open(part, "wb") as fo:
            while True:
                buf = fi.read(16 * 1048576)
                if not buf:
                    break
                fo.write(buf)
                on_bytes(len(buf))
        if os.path.getsize(part) != size:
            raise RuntimeError(f"Short copy of {src}")
        os.replace(part, dst)
    finally:
        if os.path.exists(part):
            os.unlink(part)

def write_guide(folder, text):
    """Explain the app's folder to the user, who sees it in Google Drive."""
    path = os.path.join(folder, "README.txt")
    try:
        with open(path) as f:
            if f.read() == text:
                return
    except OSError:
        pass
    with open(path, "w") as f:
        f.write(text)

def fetch(asset, label):
    path = os.path.join("/tmp", asset["name"])
    meter = Meter(label, asset["size"])
    n = 0
    with urllib.request.urlopen(asset["url"], timeout=60) as r, open(path, "wb") as f:
        while True:
            buf = r.read(4 * 1048576)
            if not buf:
                break
            f.write(buf)
            n += len(buf)
            meter.report(n)
    if n != asset["size"]:
        raise RuntimeError(f"Incomplete download of {asset['name']}")
    return path

def run(main):
    try:
        main()
    except BaseException as exc:
        traceback.print_exc()
        emit("error", error=f"{type(exc).__name__}: {exc}")
        sys.exit(1)
'''

_DOWNLOAD_BODY = r'''
import re, shutil, subprocess

try:
    import huggingface_hub
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
from huggingface_hub import HfApi, hf_hub_download

SHARD = re.compile(r"^(.+)-\d{5}-of-(\d{5})\.gguf$", re.I)

def select(repo, sizes, wanted):
    """Resolve requested filenames (expanding split shards) or a clean safetensors snapshot."""
    if not wanted:
        has_st = any(f.endswith(".safetensors") for f in sizes)
        skip = (".gguf", ".onnx", ".h5", ".msgpack", ".ot")
        if has_st:
            skip += (".bin", ".pth", ".pt")
        return [f for f in sizes if not f.lower().endswith(skip) and not f.startswith(("original/", "."))]
    out = []
    for name in wanted:
        m = SHARD.match(name)
        if m:
            mates = [f for f in sizes if (s := SHARD.match(f)) and s.group(1) == m.group(1) and s.group(2) == m.group(2)]
            if len(mates) != int(m.group(2)):
                raise RuntimeError(f"{name}: found {len(mates)} of {int(m.group(2))} shards in the repo")
            out += sorted(mates)
        elif name in sizes:
            out.append(name)
        else:
            raise RuntimeError(f"{name} does not exist in {repo}")
    return list(dict.fromkeys(out))

def tree_size(root):
    total = 0
    for base, _, names in os.walk(root):
        for n in names:
            try:
                # Allocated blocks, because downloaders may preallocate sparse files.
                st = os.stat(os.path.join(base, n))
                total += min(st.st_size, st.st_blocks * 512)
            except OSError:
                pass
    return total

def main():
    token = os.environ.get("HF_TOKEN") or None
    sizes, repo_of = {}, {}
    for source in CFG["sources"]:
        repo = source["repo_id"]
        info = HfApi(token=token).model_info(repo, files_metadata=True)
        found = {s.rfilename: int(s.size or 0) for s in info.siblings}
        chosen = select(repo, found, source["files"])
        if not chosen:
            raise RuntimeError(f"No downloadable model files in {repo}")
        for name in chosen:
            sizes[name], repo_of[name] = found[name], repo
    files = list(repo_of)
    dest, scratch = CFG["dest_dir"], CFG["scratch_dir"]
    total = sum(sizes[f] for f in files)
    to_drive = scratch != dest
    os.makedirs(dest, exist_ok=True)
    todo = [f for f in files
            if not (os.path.exists(os.path.join(dest, f)) and os.path.getsize(os.path.join(dest, f)) == sizes[f])]
    largest = max((sizes[f] for f in todo), default=0)
    os.makedirs(scratch, exist_ok=True)
    free = shutil.disk_usage(scratch).free
    need = largest if to_drive else sum(sizes[f] for f in todo)
    if need > free * 0.97:
        raise RuntimeError(f"VM disk too small: needs {need/1e9:.1f} GB, {free/1e9:.1f} GB free")

    done = sum(sizes[f] for f in files if f not in todo)
    dl = Meter("downloading", total, 0.0, 100.0)
    dl.report(done, force=True)
    for name in todo:
        # Drive is written one file at a time, so scratch only ever holds a single file.
        base = done
        work = os.path.join(scratch, ".cc_work")
        shutil.rmtree(work, ignore_errors=True)
        stop = threading.Event()
        def watch():
            while not stop.wait(1.5):
                dl.report(min(total, base + min(sizes[name], tree_size(work))))
        t = threading.Thread(target=watch, daemon=True)
        t.start()
        try:
            local = hf_hub_download(repo_of[name], name, local_dir=work, token=token)
        finally:
            stop.set()
            t.join()
        if sizes[name] and os.path.getsize(local) != sizes[name]:
            raise RuntimeError(f"{name}: size mismatch after download")
        final = os.path.join(dest, name)
        if to_drive:
            copied = [0]
            save = Meter("saving", sizes[name])
            def tick(n):
                copied[0] += n
                save.report(copied[0])
            copy_file(local, final, tick)
        else:
            os.makedirs(os.path.dirname(final), exist_ok=True)
            os.replace(local, final)
        shutil.rmtree(work, ignore_errors=True)
        done += sizes[name]
        dl.report(done, force=True)
    one_model = len(CFG["sources"]) == 1 and CFG["sources"][0]["files"]
    model = os.path.join(dest, files[0]) if one_model else dest
    emit("done", path=model, bytes=total)

run(main)
'''

_STAGE_BODY = r"""
import glob, re, shutil

SHARD = re.compile(r"^(.+)-\d{5}-of-(\d{5})\.gguf$", re.I)

def main():
    src, mm, root, drive = CFG["src"], CFG["mmproj"], CFG["dest_root"], CFG["drive_root"]
    if not os.path.exists(src):
        raise RuntimeError(f"{src} is not on Google Drive any more. Sync your Drive models and retry.")
    rel = os.path.relpath(src, drive) if src.startswith(drive) else os.path.basename(src)
    dst = os.path.join(root, rel)
    pairs = []
    if os.path.isdir(src):
        for base, _, names in os.walk(src):
            for n in names:
                s = os.path.join(base, n)
                pairs.append((s, os.path.join(dst, os.path.relpath(s, src))))
    else:
        m = SHARD.match(os.path.basename(src))
        shards = [src]
        if m:
            pat = os.path.join(glob.escape(os.path.dirname(src)), glob.escape(m.group(1)) + f"-*-of-{m.group(2)}.gguf")
            shards = sorted(glob.glob(pat))
            if len(shards) != int(m.group(2)):
                raise RuntimeError(f"Model is incomplete on Drive: {len(shards)} of {int(m.group(2))} shards")
        pairs = [(s, os.path.join(os.path.dirname(dst), os.path.basename(s))) for s in shards]
    mm_dst = None
    if mm and os.path.exists(mm):
        mm_dst = os.path.join(os.path.dirname(dst), os.path.basename(mm))
        pairs.append((mm, mm_dst))
    total = sum(os.path.getsize(s) for s, _ in pairs)
    os.makedirs(root, exist_ok=True)
    missing = sum(os.path.getsize(s) for s, d in pairs
                  if not (os.path.exists(d) and os.path.getsize(d) == os.path.getsize(s)))
    free = shutil.disk_usage(root).free
    if missing > free * 0.97:
        raise RuntimeError(f"VM disk too small: needs {missing/1e9:.1f} GB, {free/1e9:.1f} GB free. "
                           "Use 'Read directly from Drive' instead.")
    meter, seen = Meter("staging", total), [0]
    def tick(n):
        seen[0] += n
        meter.report(seen[0])
    for s, d in pairs:
        copy_file(s, d, tick)
    meter.report(seen[0], force=True)
    emit("done", path=dst, mmproj=mm_dst, bytes=total)

run(main)
"""

_LLAMA_BODY = r'''
import glob, re, shutil, subprocess, tarfile

BIN = CFG["bin_dir"]
SERVER = os.path.join(BIN, "llama-server")
BUILD_FILE = os.path.join(BIN, "build.json")

def env():
    e = dict(os.environ)
    e["LD_LIBRARY_PATH"] = CFG["ld_library_path"] + ":" + e.get("LD_LIBRARY_PATH", "")
    return e

def devices():
    """Output of --list-devices; a CPU-only or broken build has no CUDA line."""
    if not os.path.exists(SERVER):
        return ""
    r = subprocess.run([SERVER, "--list-devices"], env=env(), text=True, capture_output=True, timeout=120)
    return r.stdout + r.stderr

def has_cuda(text):
    return re.search(r"^\s*CUDA\d+", text, re.M) is not None

def driver_cuda():
    """CUDA version the driver supports. A build for a newer one lists the GPU but then
    crashes, because the driver cannot compile its kernels."""
    out = subprocess.run(["nvidia-smi"], text=True, capture_output=True).stdout
    m = re.search(r"CUDA[^:]*Version:\s*(\d+)\.(\d+)", out)
    if not m:
        raise RuntimeError("This VM has no NVIDIA GPU; pick a T4, L4, A100 or H100 runtime.")
    return [int(m.group(1)), int(m.group(2))]

def build_cuda(path):
    m = re.search(r"cuda-(\d+)\.(\d+)", os.path.basename(path))
    return [int(m.group(1)), int(m.group(2))] if m else None

def installed_cuda():
    try:
        with open(BUILD_FILE) as f:
            return json.load(f)["cuda"]
    except (OSError, ValueError):
        return None

def cached_build(driver):
    """Newest engine archive on Drive that suits the driver, unless a refresh is due."""
    hits = []
    for path in glob.glob(os.path.join(CFG["drive_cache"], "llama-*.tar.gz")):
        version = build_cuda(path)
        age_days = (time.time() - os.path.getmtime(path)) / 86400
        # New model architectures need new builds; an old one is still better than none.
        if version and version <= driver and (age_days < CFG["cache_days"] or not CFG["builds"]):
            hits.append((os.path.getmtime(path), path))
    return max(hits)[1] if hits else None

def install(archive):
    tmp = "/tmp/cc_llama_unpack"
    shutil.rmtree(tmp, ignore_errors=True)
    with tarfile.open(archive) as t:
        t.extractall(tmp, filter="data")
    os.makedirs(BIN, exist_ok=True)
    # Release archives nest everything in one folder; flatten it next to llama-server.
    for base, _, names in os.walk(tmp):
        for n in names:
            dst = os.path.join(BIN, n)
            if os.path.lexists(dst):
                os.unlink(dst)
            shutil.move(os.path.join(base, n), dst)
    shutil.rmtree(tmp, ignore_errors=True)

def move_old_cache():
    """Bring the archive from where the first versions of the app kept it."""
    old, new = CFG["old_drive_cache"], CFG["drive_cache"]
    try:
        if os.path.isdir(old) and not os.path.exists(new):
            os.makedirs(os.path.dirname(new), exist_ok=True)
            os.replace(old, new)
            os.rmdir(os.path.dirname(old))
    except OSError as exc:
        print(f"Could not tidy up the engines on Drive: {exc}", flush=True)

def main():
    move_old_cache()
    driver = driver_cuda()
    current = installed_cuda()
    found = devices() if current and current <= driver else ""
    if has_cuda(found):
        emit("done", source="vm", devices=found.strip()[-400:])
        return
    shutil.rmtree(BIN, ignore_errors=True)
    archive = cached_build(driver)
    from_cache = archive is not None
    builds = [b for b in CFG["builds"] if b["cuda"] <= driver]
    build = max(builds, key=lambda b: b["cuda"]) if builds else None
    if not from_cache:
        if build is None:
            raise RuntimeError(f"No llama.cpp CUDA build is available for this driver (CUDA {driver[0]}.{driver[1]}).")
        archive = fetch(build["server"], "engine")
    install(archive)
    found = devices()
    if not has_cuda(found) and build and build.get("runtime"):
        # The VM image lacks the matching CUDA libraries, so add the ones shipped with the release.
        install(fetch(build["runtime"], "CUDA runtime"))
        found = devices()
    if not has_cuda(found):
        raise RuntimeError("llama.cpp installed but cannot see the GPU: " + found.strip()[-600:])
    name = os.path.basename(archive).removesuffix(".tar.gz")
    with open(BUILD_FILE, "w") as f:
        json.dump({"name": name, "cuda": build_cuda(archive)}, f)
    if os.path.isdir(CFG["drive_root"]) and not from_cache:
        try:
            os.makedirs(CFG["drive_cache"], exist_ok=True)
            for old in glob.glob(os.path.join(CFG["drive_cache"], "llama-*.tar.gz")):
                os.unlink(old)
            copy_file(archive, os.path.join(CFG["drive_cache"], os.path.basename(archive)), lambda n: None)
            write_guide(CFG["app_folder"], CFG["guide"])
        except OSError as exc:
            print(f"Could not cache the engine on Drive: {exc}", flush=True)
    emit("done", source=os.path.basename(archive), devices=found.strip()[-400:])

run(main)
'''

_SD_BODY = r"""
import hashlib, shutil, stat, subprocess, zipfile

BIN = CFG["bin_dir"]
SERVER = os.path.join(BIN, "sd-server")
VERSION_FILE = os.path.join(BIN, "version.txt")

def installed():
    try:
        with open(VERSION_FILE) as f:
            return f.read() == CFG["build"]["sha256"]
    except OSError:
        return False

def unpack(archive):
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            path = os.path.join(BIN, os.path.basename(item.filename))
            if item.is_dir():
                continue
            # zipfile would write a link as a small text file, which breaks the libraries.
            if stat.S_ISLNK(item.external_attr >> 16):
                os.symlink(os.path.basename(z.read(item).decode()), path)
                continue
            with z.open(item) as src, open(path, "wb") as dst:
                shutil.copyfileobj(src, dst, 4 * 1048576)
    os.chmod(SERVER, 0o755)

def main():
    if not installed():
        archive = fetch(CFG["build"], "image engine")
        with open(archive, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != CFG["build"]["sha256"]:
                raise RuntimeError("The image engine download is damaged. Try again.")
        shutil.rmtree(BIN, ignore_errors=True)
        os.makedirs(BIN)
        unpack(archive)
        os.unlink(archive)
        env = {**os.environ, "LD_LIBRARY_PATH": CFG["ld_library_path"]}
        check = subprocess.run([SERVER, "--help"], env=env, text=True, capture_output=True, timeout=60)
        if check.returncode != 0:
            raise RuntimeError("The image engine does not run on this VM: " + check.stderr[-400:])
        with open(VERSION_FILE, "w") as f:
            f.write(CFG["build"]["sha256"])
    emit("done")

run(main)
"""

# One tested build: its command line options change between releases.
SD_BUILD = {
    "name": "sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip",
    "url": "https://github.com/leejet/stable-diffusion.cpp/releases/download/"
    "master-1352-400a530/sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip",
    "size": 1_110_108_999,
    "sha256": "371de58a09cde25469771796e8d7fdd49d81d902bd8c722ec7bf110aa2abb4ef",
}

_VLLM_BODY = r"""
import importlib.util, subprocess

def main():
    if importlib.util.find_spec("vllm") is None:
        emit("progress", phase="installing vLLM", done=0, total=0, pct=0.0, speed_mbps=0.0)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vllm"])
    emit("done")

run(main)
"""


def job_script(body: str, cfg: dict[str, Any]) -> str:
    """A complete program for `run_remote_job`: shared helpers, settings as CFG, then `body`."""
    # repr() of the JSON keeps every user-supplied string inert inside the generated source.
    return f"{_SCRIPT_PRELUDE}\nCFG = json.loads({json.dumps(cfg)!r})\n{body}"


def download_script(
    sources: list[tuple[str, list[str]]], dest_dir: str, scratch_dir: str | None = None
) -> str:
    """Download files of one or more HF repositories into `dest_dir`.

    `sources` pairs a repository with the wanted files, or with [] for a full snapshot.
    When `scratch_dir` differs from `dest_dir`, each file is completed on local disk and then
    copied, which keeps partial downloads and random writes off the Drive mount.
    """
    return job_script(
        _DOWNLOAD_BODY,
        {
            "sources": [{"repo_id": repo_id, "files": files} for repo_id, files in sources],
            "dest_dir": dest_dir,
            "scratch_dir": scratch_dir or dest_dir,
        },
    )


def stage_script(src: str, mmproj: str | None, drive_root: str, dest_root: str) -> str:
    """Copy a Drive model (all shards, plus its vision projector) to the VM's local disk."""
    return job_script(
        _STAGE_BODY,
        {"src": src, "mmproj": mmproj, "drive_root": drive_root, "dest_root": dest_root},
    )


def llama_install_script(
    builds: list[dict[str, Any]],
    *,
    bin_dir: str,
    ld_library_path: str,
    drive_cache: str = ENGINES_FOLDER,
    old_drive_cache: str = OLD_ENGINES_FOLDER,
    drive_root: str = DRIVE_ROOT,
    app_folder: str = APP_FOLDER,
) -> str:
    """Install a CUDA llama-server build and prove that it can see the GPU."""
    return job_script(
        _LLAMA_BODY,
        {
            "builds": builds,
            "bin_dir": bin_dir,
            "ld_library_path": ld_library_path,
            "drive_cache": drive_cache,
            "old_drive_cache": old_drive_cache,
            "drive_root": drive_root,
            "app_folder": app_folder,
            "guide": GUIDE,
            "cache_days": 14,
        },
    )


def sd_install_script(*, bin_dir: str, ld_library_path: str) -> str:
    """Install the stable-diffusion.cpp server, which makes the images."""
    return job_script(
        _SD_BODY, {"build": SD_BUILD, "bin_dir": bin_dir, "ld_library_path": ld_library_path}
    )


def vllm_install_script() -> str:
    """Install vLLM on the VM when it is missing."""
    return job_script(_VLLM_BODY, {})


def launch_code(
    command: list[str],
    *,
    log_path: str,
    pid_path: str,
    env: dict[str, str] | None = None,
) -> str:
    """Kernel code that starts `command` detached in its own process group."""
    return (
        f"{PROCESS_HELPERS}\nimport subprocess\n"
        f"cc_kill({pid_path!r})\n"
        f"cc_env = dict(os.environ); cc_env.update({env or {}!r})\n"
        f"with open({log_path!r}, 'wb') as cc_log:\n"
        f"    cc_p = subprocess.Popen({command!r}, stdout=cc_log, stderr=subprocess.STDOUT,\n"
        "        stdin=subprocess.DEVNULL, start_new_session=True, env=cc_env)\n"
        f"with open({pid_path!r}, 'w') as cc_f:\n"
        "    cc_f.write(str(cc_p.pid))\n"
        "print('PID=' + str(cc_p.pid))\n"
    )


def tail_code(log_path: str, pid_path: str, offset: int, limit: int = 65536) -> str:
    """Kernel code that prints new complete log lines after `offset` and process liveness."""
    return (
        f"{PROCESS_HELPERS}\nimport json\n"
        # Liveness is sampled first: a process that dies in between is seen on the next poll.
        f"cc_pid = cc_read_pid({pid_path!r}); cc_up = cc_pid is not None and cc_alive(cc_pid)\n"
        "cc_b = b''\n"
        f"if os.path.exists({log_path!r}):\n"
        f"    with open({log_path!r}, 'rb') as cc_f:\n"
        f"        cc_f.seek({offset}); cc_b = cc_f.read({limit})\n"
        f"cc_cut = len(cc_b) if len(cc_b) == {limit} and b'\\n' not in cc_b else cc_b.rfind(b'\\n') + 1\n"
        "if not cc_up and cc_cut == 0: cc_cut = len(cc_b)\n"
        f"print(json.dumps({{'alive': cc_up, 'offset': {offset} + cc_cut, "
        "'text': cc_b[:cc_cut].decode('utf-8', 'replace')}))\n"
    )


def parse_last_json(stdout: str) -> dict[str, Any] | None:
    """Return the JSON object on the last non-empty line of kernel output, if there is one."""
    lines = stdout.strip().splitlines()
    if not lines:
        return None
    try:
        value = json.loads(lines[-1])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


async def start_process(session_name: str, code: str) -> str:
    """Run `launch_code` output on the VM, again if the connection drops, and return its output.

    Repeating is safe because the code first ends whatever an earlier attempt started.
    """
    for attempt in range(1, _START_ATTEMPTS + 1):
        stdout, stderr, ok = await colab_bridge.execute_code(session_name, code, timeout=60.0)
        if ok:
            return stdout
        if attempt < _START_ATTEMPTS:
            await asyncio.sleep(2.0 * attempt)
    raise ColabBridgeError(f"Could not start a job on the VM: {stderr[-600:]}")


async def run_remote_job(
    session_name: str,
    script: str,
    on_progress: ProgressHandler | None = None,
    *,
    env: dict[str, str] | None = None,
    poll_sec: float = 1.5,
    stall_timeout_sec: float = 900.0,
) -> dict[str, Any]:
    """Run `script` detached on the VM and return its ``done`` event.

    Cancelling the awaiting task kills the remote process. Raises ColabBridgeError when the
    script reports an error, dies, or stays silent for `stall_timeout_sec`.
    """
    job_id = uuid.uuid4().hex[:12]
    base = f"{JOB_DIR}/{job_id}"
    paths = {"log": f"{base}.log", "pid": f"{base}.pid"}
    setup = (
        "import os, pathlib, sys\n"
        f"os.makedirs({JOB_DIR!r}, mode=0o700, exist_ok=True)\n"
        f"pathlib.Path({base + '.py'!r}).write_text({script!r})\n"
    )
    launch = launch_code(
        ["python3", "-u", f"{base}.py"],
        log_path=paths["log"],
        pid_path=paths["pid"],
        env=env,
    )
    try:
        await start_process(session_name, setup + launch)

        noise: list[str] = []
        async for text in follow_log(
            session_name, paths["log"], paths["pid"], poll_sec, stall_timeout_sec
        ):
            for line in text.splitlines():
                event = parse_last_json(line) if line.startswith("{") else None
                kind = event.get("type") if event else None
                if kind == "done":
                    return event or {}
                if kind == "error":
                    raise ColabBridgeError(str((event or {}).get("error")))
                if kind == "progress" and event and on_progress:
                    await on_progress(event)
                elif line.strip():
                    noise = [*noise[-20:], line]
        raise ColabBridgeError("The job on the VM stopped early:\n" + "\n".join(noise))
    finally:
        await _end_job(session_name, base, (".py", ".log"))


async def follow_log(
    session_name: str, log_path: str, pid_path: str, poll_sec: float, stall_timeout_sec: float
) -> AsyncIterator[str]:
    """Yield what a detached process writes, until it has ended and everything was read."""
    offset, failed_polls = 0, 0
    last_output = time.monotonic()
    while True:
        await asyncio.sleep(poll_sec)
        try:
            stdout, stderr, ok = await colab_bridge.execute_code(
                session_name, tail_code(log_path, pid_path, offset), timeout=30.0
            )
        except ColabBridgeError:
            raise  # signed out, or the VM is gone
        except Exception as exc:
            stdout, stderr, ok = "", str(exc), False
        info = parse_last_json(stdout) if ok else None
        if info is None:
            failed_polls += 1
            if failed_polls >= _MAX_FAILED_POLLS:
                raise ColabBridgeError(f"Lost contact with the VM: {stderr[-400:]}")
            continue
        failed_polls = 0
        if info["offset"] > offset:
            offset = info["offset"]
            last_output = time.monotonic()
            yield info["text"]
        elif not info["alive"]:
            return
        if time.monotonic() - last_output > stall_timeout_sec:
            raise ColabBridgeError("The job on the VM stopped making progress.")


async def _end_job(session_name: str, base: str, extensions: tuple[str, ...]) -> None:
    """Kill the job's process group and remove its files; also runs when the caller is cancelled."""
    cleanup = f"{PROCESS_HELPERS}\ncc_kill({base + '.pid'!r}, grace=2.0)\n" + "\n".join(
        f"try: os.unlink({base + ext!r})\nexcept OSError: pass" for ext in extensions
    )
    with contextlib.suppress(Exception):
        await asyncio.shield(colab_bridge.execute_code(session_name, cleanup, timeout=20.0))


async def run_user_code(
    session_name: str,
    code: str,
    language: Literal["python", "bash"],
    on_output: Callable[[str], None],
    *,
    timeout_sec: float,
    poll_sec: float = 1.0,
) -> int:
    """Run code as its own process in WORK_DIR, pass on its output, and return its exit code.

    A process of its own leaves the notebook kernel free, which the app needs for everything else.
    """
    base = f"{JOB_DIR}/{uuid.uuid4().hex[:12]}"
    program = "python3 -u" if language == "python" else "bash"
    setup = (
        "import os, pathlib\n"
        f"os.makedirs({JOB_DIR!r}, mode=0o700, exist_ok=True)\n"
        f"pathlib.Path({base + '.src'!r}).write_text({code!r})\n"
    )
    launch = launch_code(
        ["bash", "-c", f"cd {WORK_DIR} && {program} {base}.src; echo $? > {base}.exit"],
        log_path=f"{base}.log",
        pid_path=f"{base}.pid",
    )
    try:
        await start_process(session_name, setup + launch)
        async with asyncio.timeout(timeout_sec):
            # Silence is normal for long calculations, so only the time limit ends them.
            async for text in follow_log(
                session_name, f"{base}.log", f"{base}.pid", poll_sec, timeout_sec
            ):
                on_output(text)
        stdout, stderr, ok = await colab_bridge.execute_code(
            session_name, f"print(open({base + '.exit'!r}).read())", timeout=30.0
        )
        if not ok:
            raise ColabBridgeError(f"The program ended without an exit code: {stderr[-300:]}")
        return int(stdout.strip())
    except TimeoutError as exc:
        raise ColabBridgeError(
            f"Stopped after {timeout_sec / 60:.0f} minutes, the time limit for this run."
        ) from exc
    finally:
        await _end_job(session_name, base, (".src", ".log", ".exit"))

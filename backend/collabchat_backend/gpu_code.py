"""Keeps the GPU code that a VM has prepared in Google Drive, for the next new VM.

llama.cpp ships its GPU routines in a general form. A T4's driver translates them for its chip
on first use, which takes minutes and is lost with the VM. The result is about 20 MB, and it fits
any VM with the same GPU, driver and engine build, so those three make up the file name.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from collabchat_backend.drive_layout import APP_FOLDER, DRIVE_ROOT, GUIDE
from collabchat_backend.remote_jobs import job_script

VM_FOLDER = "/content/.cuda-cache"
# GPUs whose code llama.cpp does not ship ready to use.
SLOW_GPUS = frozenset({"T4"})

_COMMON = r"""
import glob, re, shutil, subprocess, tarfile

LOCAL = CFG["vm_folder"]
# Number of files that Drive is known to have.
MARK = LOCAL + ".saved"

def prepared():
    '''Size and time of every piece of prepared code on this VM.'''
    found = {}
    for base, _, names in os.walk(LOCAL):
        for n in names:
            path = os.path.join(base, n)
            st = os.stat(path)
            found[os.path.relpath(path, LOCAL)] = (st.st_size, st.st_mtime_ns)
    return found

def target():
    '''The file on Drive that suits this GPU, driver and engine build.'''
    row = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         text=True, capture_output=True, check=True).stdout.splitlines()[0]
    gpu, driver = (part.strip() for part in row.split(","))
    with open(os.path.join(CFG["bin_dir"], "build.json")) as f:
        build = json.load(f)["name"]
    gpu = re.sub(r"[^\w.-]+", "-", re.sub(r"^(NVIDIA|Tesla)\s+", "", gpu))
    return os.path.join(CFG["app_folder"], "gpu-code", gpu, f"{build}_driver-{driver}.tar.gz")

def mark(count):
    with open(MARK, "w") as f:
        f.write(str(count))
"""

_CHECK_BODY = r"""
def main():
    emit("done", prepared=bool(prepared()), drive=os.path.isdir(CFG["drive_root"]))

run(main)
"""

_RESTORE_BODY = r"""
def best_match(exact):
    '''The code of this engine build, or else of the latest one: what they share is reused.'''
    if os.path.exists(exact):
        return exact
    same_driver = "_driver-" + exact.rsplit("_driver-", 1)[1]
    others = glob.glob(os.path.join(os.path.dirname(exact), "*" + same_driver))
    return max(others, key=os.path.getmtime, default=None)

def main():
    if prepared():
        emit("done", source="vm")
        return
    if not os.path.isdir(CFG["drive_root"]):
        emit("done", source="no drive")
        return
    saved = best_match(target())
    if saved is None:
        emit("done", source="nothing saved")
        return
    archive, fresh = "/tmp/cc_gpu_code.tar.gz", LOCAL + ".new"
    for path in (LOCAL, fresh):
        shutil.rmtree(path, ignore_errors=True)
    shutil.copyfile(saved, archive)
    try:
        with tarfile.open(archive) as t:
            t.extractall(fresh, filter="data")
    except (tarfile.TarError, EOFError, OSError) as exc:
        # The next save replaces it.
        shutil.rmtree(fresh, ignore_errors=True)
        os.unlink(saved)
        emit("done", source="damaged", detail=str(exc))
        return
    os.replace(fresh, LOCAL)
    mark(len(prepared()))
    emit("done", source="drive")

run(main)
"""

_SAVE_BODY = r"""
KEEP = 2

def pack(archive):
    '''Pack the code while nothing changes in it, so that no half-written piece is kept.'''
    for _ in range(5):
        before = prepared()
        with tarfile.open(archive, "w:gz", compresslevel=1) as t:
            t.add(LOCAL, arcname=".")
        if prepared() == before:
            return len(before)
        time.sleep(3)
    raise RuntimeError("The GPU code is still changing.")

def on_drive(saved):
    '''How many files Drive has, also when it was connected only after this VM made its own.'''
    try:
        with open(MARK) as f:
            return int(f.read())
    except (OSError, ValueError):
        pass
    try:
        with tarfile.open(saved) as t:
            return sum(m.isfile() for m in t)
    except (OSError, EOFError, tarfile.TarError):
        return 0

def main():
    if not os.path.isdir(CFG["drive_root"]) or not prepared():
        emit("done", saved=False)
        return
    archive, saved = "/tmp/cc_gpu_code.tar.gz", target()
    if len(prepared()) <= on_drive(saved):
        emit("done", saved=False)
        return
    count = pack(archive)
    size = os.path.getsize(archive)
    copy_file(archive, saved, lambda n: None)
    mark(count)
    # Other drivers and engine builds need their own; only the latest few are of use.
    folder = os.path.dirname(saved)
    kept = sorted((os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(".tar.gz")),
                  key=os.path.getmtime, reverse=True)
    for old in kept[KEEP:]:
        os.unlink(old)
    write_guide(CFG["app_folder"], CFG["guide"])
    emit("done", saved=True, name=os.path.basename(saved), bytes=size)

run(main)
"""


_BODIES = {"check": _CHECK_BODY, "restore": _RESTORE_BODY, "save": _SAVE_BODY}


@dataclass(frozen=True)
class Places:
    """Where the engine, the prepared code and Drive are on the VM."""

    bin_dir: str
    vm_folder: str = VM_FOLDER
    drive_root: str = DRIVE_ROOT
    app_folder: str = APP_FOLDER


def gpu_code_script(step: Literal["check", "restore", "save"], places: Places) -> str:
    """Script for the VM.

    `check` reports whether the VM has prepared code and can read Drive, `restore` brings the code
    from Drive to a VM that has none, and `save` stores it when this VM has more than Drive.
    """
    return job_script(_COMMON + _BODIES[step], {**asdict(places), "guide": GUIDE})

"""What agents can ask for: checks each request and describes it for the user."""

from __future__ import annotations

import asyncio
import posixpath
from pathlib import Path

from colab_cli.contents import ContentsClient

from collabchat_backend.agents import Action, AgentError, agent_desk
from collabchat_backend.colab_bridge import colab_bridge
from collabchat_backend.config import settings
from collabchat_backend.db import db
from collabchat_backend.engine_manager import engine_manager
from collabchat_backend.event_bus import event_bus
from collabchat_backend.gpu_catalog import GPU_CATALOG
from collabchat_backend.hf_hub import hf_hub
from collabchat_backend.model_plan import model_planner
from collabchat_backend.remote_jobs import run_user_code
from collabchat_backend.schemas import (
    AgentCall,
    AgentFact,
    AgentRequest,
    ColabSessionInfo,
    ConnectDriveArgs,
    CopyFileArgs,
    DriveModelRecord,
    GpuTier,
    LoadModelArgs,
    LoadModelRequest,
    ModelPlan,
    PlanPick,
    RunCodeArgs,
    StartVmArgs,
    StopVmArgs,
)

# The Colab file API sends a file in one piece, as text.
_MAX_FILE_BYTES = 200 * 1024 * 1024
_LOADING = ("provisioning", "mounting_drive", "staging", "starting")


async def prepare(request: AgentRequest) -> Action:
    """Check a request and describe it. Nothing is started or changed here."""
    args = request.action
    match args:
        case StartVmArgs():
            return await _start_vm(args)
        case StopVmArgs():
            return await _stop_vm(args)
        case RunCodeArgs():
            return await _run_code(args)
        case CopyFileArgs():
            return await _copy_file(args)
        case ConnectDriveArgs():
            return await _connect_drive(args)
        case LoadModelArgs():
            return await _load_model(args)


async def _find_vm(name: str | None) -> ColabSessionInfo:
    listed = await colab_bridge.list_sessions()
    usable = [s for s in listed.sessions if not s.is_orphan]
    if name:
        found = next((s for s in usable if s.name == name), None)
        if found is None:
            names = ", ".join(s.name for s in usable) or "none"
            raise AgentError(f"No VM is called '{name}'. Running: {names}.")
        return found
    if not usable:
        raise AgentError("No VM is running. Start one with start_vm first.")
    if len(usable) > 1:
        raise AgentError(f"Name the VM: {', '.join(s.name for s in usable)} are running.")
    return usable[0]


async def _publish_sessions() -> None:
    listed = await colab_bridge.list_sessions()
    event_bus.publish("sessions_updated", listed.model_dump())


def _rate(gpu: GpuTier) -> AgentFact:
    return AgentFact(label="Cost", value=f"About {GPU_CATALOG[gpu].est_cu_per_hour} units per hour")


async def _start_vm(args: StartVmArgs) -> Action:
    spec = GPU_CATALOG[args.gpu]
    if args.high_ram and not spec.supports_high_mem:
        raise AgentError(f"{args.gpu} has no high-RAM version.")

    async def run(_call: AgentCall) -> str:
        created = await colab_bridge.allocate_session(gpu=args.gpu, high_mem=args.high_ram)
        engine_manager.touch_activity()
        await _publish_sessions()
        limit = engine_manager.status.idle_timeout_min
        note = f" CollabChat stops it after {limit} idle minutes." if limit else ""
        return f"VM '{created.name}' with {created.accelerator} is running.{note}"

    facts = [AgentFact(label="GPU", value="None" if args.gpu == "CPU" else spec.name)]
    if args.high_ram:
        facts.append(AgentFact(label="Memory", value="High-RAM, at a higher rate"))
    name = "a Colab VM without GPU" if args.gpu == "CPU" else f"a Colab VM with {args.gpu}"
    return Action("start_vm", f"Start {name}", run, [*facts, _rate(args.gpu)])


async def _stop_vm(args: StopVmArgs) -> Action:
    vm = await _find_vm(args.vm)
    has_model = vm.name == engine_manager.status.session_name

    async def run(_call: AgentCall) -> str:
        if vm.name == engine_manager.status.session_name:
            await engine_manager.unload_model(stop_vm=True)
        else:
            await colab_bridge.stop_session(vm.name)
        await _publish_sessions()
        return f"VM '{vm.name}' was stopped. Files on its disk are gone; Google Drive is kept."

    facts = [
        AgentFact(label="VM", value=f"{vm.name} ({vm.accelerator})"),
        AgentFact(label="Deletes", value="All files on this VM. Google Drive is kept."),
    ]
    if has_model:
        model = engine_manager.status.model_name or "the loaded model"
        facts.append(AgentFact(label="Unloads", value=model))
    return Action("stop_vm", f"Stop the {vm.accelerator} VM", run, facts)


async def _run_code(args: RunCodeArgs) -> Action:
    vm = await _find_vm(args.vm)

    async def run(call: AgentCall) -> str:
        keep_awake = asyncio.create_task(_keep_awake())
        try:
            exit_code = await run_user_code(
                vm.name,
                args.code,
                args.language,
                lambda text: agent_desk.add_output(call, text),
                timeout_sec=args.timeout_minutes * 60,
            )
        finally:
            keep_awake.cancel()
        return f"Exit code {exit_code}."

    facts = [AgentFact(label="VM", value=f"{vm.name} ({vm.accelerator})")]
    if vm.drive_mounted:
        facts.append(AgentFact(label="Can reach", value="Your Google Drive, which is connected"))
    kind = "Python" if args.language == "python" else "a shell command"
    return Action("run_code", f"Run {kind} on Colab", run, facts, detail=args.code)


async def _keep_awake() -> None:
    """Keep the idle guard from stopping the VM under a running program."""
    while True:
        engine_manager.touch_activity()
        await asyncio.sleep(30)


async def _copy_file(args: CopyFileArgs) -> Action:
    vm = await _find_vm(args.vm)
    local = Path(args.local_path).expanduser()
    if not local.is_absolute():
        raise AgentError("local_path must be a full path on this Mac.")
    # Links are followed here, so that the user sees the file that is really used.
    local = local.resolve()
    if any(part.startswith(".") for part in local.parts):
        # Keys, tokens and shell settings live there.
        raise AgentError("Hidden files and folders on this Mac cannot be copied.")
    remote = posixpath.normpath(posixpath.join("/content", args.vm_path))
    if not remote.startswith("/content/"):
        raise AgentError("vm_path must be a file in /content.")

    if args.direction == "to_vm":
        if not local.is_file():
            raise AgentError(f"There is no file {local}.")
        if local.stat().st_size > _MAX_FILE_BYTES:
            raise AgentError("Files over 200 MB cannot be sent this way. Use Google Drive.")
        title = f"Send {local.name} to Colab"
    else:
        if local.is_dir():
            raise AgentError(f"{local} is a folder. Name the file to write.")
        if not local.parent.is_dir():
            raise AgentError(f"There is no folder {local.parent}.")
        if local.exists() and not args.overwrite:
            raise AgentError(f"{local} exists already. Choose another name or set overwrite.")
        title = f"Save {posixpath.basename(remote)} to this Mac"

    def transfer() -> int:
        client = ContentsClient(colab_bridge.fresh_session(vm.name))
        if args.direction == "to_vm":
            client.upload(str(local), remote)
            return local.stat().st_size
        if _remote_size(client, remote) > _MAX_FILE_BYTES:
            raise AgentError("Files over 200 MB cannot be fetched this way. Use Google Drive.")
        # Written beside the target first, so a broken transfer never leaves half a file there.
        partial = local.with_name(f".{local.name}.part")
        try:
            client.download(remote, str(partial))
            partial.replace(local)
        finally:
            partial.unlink(missing_ok=True)
        return local.stat().st_size

    async def run(_call: AgentCall) -> str:
        engine_manager.touch_activity()
        size = await asyncio.to_thread(transfer)
        target = remote if args.direction == "to_vm" else str(local)
        return f"Copied {size:,} bytes to {target}."

    facts = [
        AgentFact(label="On this Mac", value=str(local)),
        AgentFact(label="On the VM", value=f"{remote} ({vm.name})"),
    ]
    if args.direction == "from_vm" and local.exists():
        facts.append(AgentFact(label="Replaces", value="The file that is there now"))
    return Action("transfer_files", title, run, facts)


def _remote_size(client: ContentsClient, remote: str) -> int:
    folder = client.list_dir(posixpath.dirname(remote)).get("content") or []
    name = posixpath.basename(remote)
    entry = next((e for e in folder if e.get("name") == name), None)
    if entry is None:
        raise AgentError(f"There is no file {remote} on the VM.")
    return int(entry.get("size") or 0)


async def _connect_drive(args: ConnectDriveArgs) -> Action:
    vm = await _find_vm(args.vm)

    async def run(_call: AgentCall) -> str:
        result = await colab_bridge.mount_drive(vm.name, path=settings.drive_mount_path)
        if result.status == "error":
            raise AgentError(result.message)
        if result.status == "consent_required" and not await colab_bridge.wait_for_mount_completion(
            vm.name, timeout_sec=300.0
        ):
            raise AgentError("Google Drive access was not approved.")
        await _publish_sessions()
        return f"Google Drive is at {settings.drive_mount_path}/MyDrive on '{vm.name}'."

    facts = [
        AgentFact(label="VM", value=f"{vm.name} ({vm.accelerator})"),
        AgentFact(label="Gives", value="Code on this VM can read and change your Drive files"),
    ]
    return Action("connect_drive", "Connect your Google Drive to Colab", run, facts)


async def _load_model(args: LoadModelArgs) -> Action:
    if bool(args.repo_id) == bool(args.drive_model_id):
        raise AgentError("Give either repo_id or drive_model_id.")
    record = None
    if args.drive_model_id:
        record = await db.get_drive_model(args.drive_model_id)
        if record is None:
            raise AgentError(f"There is no Drive model '{args.drive_model_id}'.")
        if record.engine_hint == "sd.cpp":
            raise AgentError("This model creates images. Load it in the CollabChat window.")
        plan = await model_planner.for_drive(record)
    else:
        plan = await model_planner.for_repo(args.repo_id or "")
    choice = _choose(plan, args)
    request = await _load_request(plan, choice, args, record)

    async def run(call: AgentCall) -> str:
        try:
            await engine_manager.load_model(request)
            return await _until_loaded(call)
        except asyncio.CancelledError:
            await engine_manager.cancel_load()
            raise

    name = record.name if record else (plan.repo_id or "").split("/")[-1]
    facts = [
        AgentFact(label="Version", value=choice.label),
        AgentFact(label="GPU", value=choice.gpu),
        AgentFact(label="Context", value=f"{choice.context_length:,} tokens"),
        _rate(choice.gpu),
    ]
    current = engine_manager.status
    if current.state == "running" or current.state in _LOADING:
        facts.append(AgentFact(label="Replaces", value=current.model_name or "The loaded model"))
    return Action("load_model", f"Load {name}", run, facts)


def _choose(plan: ModelPlan, args: LoadModelArgs) -> PlanPick:
    """The recommended setup, changed where the agent asked for something specific."""
    pick = next((p for p in plan.picks if p.purpose == args.purpose), None)
    if args.filename:
        option = next((o for o in plan.options if o.filename == args.filename), None)
        if option is None:
            raise AgentError(f"There is no {args.filename} in this repository.")
    elif pick is not None:
        option = next(o for o in plan.options if o.filename == pick.filename)
    else:
        raise AgentError("This model does not fit on any Colab GPU.")

    kv = "f16" if plan.engine == "vllm" else "q8_0"
    fits_by_price = [
        g
        for g in sorted(option.gpus, key=lambda g: GPU_CATALOG[g].est_cu_per_hour)  # type: ignore[index]
        if option.gpus[g].max_context[kv] >= (args.context_length or 2048)
    ]
    wanted = args.gpu or (pick.gpu if pick and pick.gpu in fits_by_price else None)
    gpu = wanted or next(iter(fits_by_price), None)
    longest = option.gpus[gpu].max_context[kv] if gpu else 0
    if gpu is None or longest == 0 or (args.context_length or 0) > longest:
        reach = {g: r.max_context[kv] for g, r in option.gpus.items()}
        raise AgentError(f"That does not fit. Longest context by GPU for {option.label}: {reach}.")
    context = args.context_length or min(longest, pick.context_length if pick else longest)
    return PlanPick(
        purpose=args.purpose,
        filename=option.filename,
        label=option.label,
        gpu=gpu,  # type: ignore[arg-type]
        context_length=context,
        tok_per_sec=option.gpus[gpu].tok_per_sec,
        units_per_hour=GPU_CATALOG[gpu].est_cu_per_hour,  # type: ignore[index]
        meets_target=True,
    )


async def _load_request(
    plan: ModelPlan, choice: PlanPick, args: LoadModelArgs, record: DriveModelRecord | None
) -> LoadModelRequest:
    projector = None
    if plan.engine == "llama.cpp" and args.repo_id:
        projector = (await hf_hub.get_repo_detail(args.repo_id)).projector
    return LoadModelRequest(
        gpu=choice.gpu,
        engine=plan.engine,
        model_source="drive" if record else "huggingface",
        drive_model_id=record.id if record else None,
        hf_repo_id=args.repo_id,
        hf_filename=None if record else choice.filename,
        hf_mmproj_filename=projector.filename if projector else None,
        context_length=choice.context_length,
        max_model_len=choice.context_length,
        # Code that agents run could then read the Drive, which is a question of its own.
        auto_mount_drive=record is not None,
    )


async def _until_loaded(call: AgentCall) -> str:
    """Follow the load, passing on each step, until the model answers or has failed."""
    last = ""
    while True:
        status = engine_manager.status
        if status.state == "running":
            return (
                f"{status.model_name} is ready on {status.gpu} with a context of "
                f"{status.context_length:,} tokens. Ask it with ask_model."
            )
        if status.state in ("error", "idle"):
            raise AgentError(status.error_message or "Loading was cancelled in CollabChat.")
        if status.progress_message != last:
            last = status.progress_message
            agent_desk.add_output(call, f"{last}\n")
        await asyncio.sleep(1.0)

# CollabChat Architecture & Token Lifecycle Reference

## 1. System Overview

CollabChat is a native macOS Desktop Application (**Electron** + **React/TypeScript/Tailwind**) backed by a local Python **FastAPI** sidecar (`127.0.0.1:8765`) that orchestrates remote **Google Colab** GPU/CPU runtimes via **`google-colab-cli` (`v0.8.1+`)**.

```mermaid
flowchart LR
    UI["Electron + React UI\n(LM Studio / Unsloth Style)"] <--> API["Local FastAPI Sidecar\n127.0.0.1:8765 + SQLite"]
    Ext["External Clients\n(Cursor, Cline, Python SDK)"] <--> OAI["OpenAI Proxy Server\n127.0.0.1:1234/v1"]
    OAI <--> API
    API <--> CLI["colab_cli v0.8.1\n(Auth, CCU, Sessions, DriveFS Hook)"]
    API <--> PROV["Online providers\n(user's own API keys, Keychain)"]
    API <--> SSH["OpenSSH -L 18080:127.0.0.1:28080\n(ProxyCommand: colab ssh --proxy-mode)"]
    SSH <--> ENG["Colab GPU VM (T4/L4/A100/H100)\nllama-server, vLLM or sd-server :28080"]
    ENG <--> NVME["VM NVMe Staging\n/content/models"]
    NVME <--> DRV["Google Drive FUSE\n/content/drive/MyDrive/CollabChat/models"]
```

## 2. Verified `google-colab-cli` v0.8.1 Token & Access Lifecycle

Audited directly from `colab_cli/auth.py`, `colab_cli/common.py`, `colab_cli/commands/automation.py`, and `colab_cli/commands/ssh.py`:

| Layer | Token / Mechanism | Expiration | Auto-Refresh | Practical Impact & Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| **CLI OAuth2 Access Token** | Bearer token in OS Keychain (`google-colab-cli/oauth_token`) | **1 hour (3600s)** | **Yes** (`google.oauth2.credentials.Credentials.refresh`) | Transparently refreshed before API calls; verified via `/api/auth/verify` against `oauth2.googleapis.com/tokeninfo`. |
| **CLI OAuth2 Refresh Token** | Google Cloud SDK production client (`764086051850-...`) | **Long-lived (up to 6 months unused)** | N/A | **Not** subject to the 7-day GCP "Testing" app cap for personal `@gmail.com` accounts. Invalidated only on 6-month inactivity, password reset, manual revocation, 100-token FIFO eviction, or Google Workspace org session policy. |
| **Runtime Proxy Token** | `runtimeProxyInfo.token` for Jupyter kernel & `/colab/ssh` WS | **1 hour (3600s)** | **Yes** (`TOKEN_REFRESH_MARGIN = 5m`) | `colab_cli` v0.8.1 auto-refreshes via `list_assignments()`. CollabChat adds an **SSH Tunnel Watchdog** that refreshes the proxy token and reconnects `-L` without killing `llama-server`/`vLLM`. |
| **Google Drive Mount (`dfs_ephemeral`)** | Colab `credentials-propagation` hook for FUSE `/content/drive` | **Per-VM runtime (~12–24h or ~90m idle)** | **No** | Google asks for approval once for every new VM (seen in live tests). CollabChat intercepts `unauthorized_redirect_uri`, opens the in-app **Drive Consent Modal**, then polls with `dryrun=true` and continues as soon as the approval is there. Downloads prefer a running VM that already has Drive, which avoids another approval. |
| **Colab VM Runtime** | Assigned T4 / L4 / G4 / A100 / H100 / CPU VM | **~12h standard / ~24h Pro+ / ~90m idle** | No | Protected by **Auto-Idle Shutdown Watchdog** and **Electron Quit Guard** to prevent Compute Unit leakage. |

### Asking for a VM (`vm_request.py`)

- **Like the CLI** (`colab.research.google.com/tun/m/assign`): needs no setup, but Google cuts the request off after 30 s with HTTP 503. The app asks once, then looks for 60 s whether the VM arrives anyway, and takes it over so that it does not run unnoticed.
- **Official Colab API** (`colaboratory.googleapis.com/v1beta/runtimes`): used for L4 and better once Settings has the ID of a Google Cloud project with that API turned on. It returns an operation that the app waits for, up to 2 minutes. Whatever goes wrong, the app deletes the runtime by the ID it chose. The VM is then matched by URL in the CLI's list, so everything else treats both kinds alike.

## 3. Inference Engines & Hybrid Drive Storage

- **`llama.cpp` (`llama-server`)**:
  - Default engine for GGUF & **Unsloth Dynamic 2.0 GGUF** models.
  - Picks the newest official CUDA build that is not newer than the VM's driver (minor version included) and keeps it in `MyDrive/CollabChat/engines/llama.cpp/` for 14 days.
  - Sends one warm-up request before reporting "Ready": on a T4 the driver compiles the kernels on first use, which takes minutes.
  - `gpu_code.py` keeps the compiled kernels (`CUDA_CACHE_PATH`, about 27 MB packed) in `MyDrive/CollabChat/gpu-code/<GPU>/<engine build>_driver-<version>.tar.gz`. It restores them before the engine starts, and saves after the warm-up and on unload if the VM has more than Drive. The newest two files per GPU stay.
  - For a model from Hugging Face on a T4, Drive is mounted from a kernel of its own while the model downloads, because a mount blocks its kernel until the user approves. The load waits at most 30 s for the approval, before the engine is installed, since the saved code fits the engine build on Drive. Agents' loads never ask for Drive this way.
  - Supports `--ctx-size`, `--n-gpu-layers`, `--flash-attn`, `--cache-type-k/v`, `--mmproj` vision adapters, `--jinja`, and `--reasoning-format deepseek`.
- **`vLLM`**:
  - Optional high-throughput engine for safetensors, FP8, and AWQ models on L4, A100, and H100.
- **`stable-diffusion.cpp` (`sd-server`)**:
  - Creates and edits images. The models are listed in `image_models.py`, since each one combines files of several repositories. They are saved on Drive as one folder, `image--<id>`.
  - One pinned, checksummed build (`SD_BUILD` in `remote_jobs.py`), because its options change between releases.
- **Hybrid Smart Storage**:
  - **Permanent library**: `MyDrive/CollabChat/models/` on Google Drive + local SQLite metadata cache (`drive_models`) so the model catalog stays browsable even when all Colab VMs are stopped.
  - **Cheap CPU VM Downloader**: Downloads Hugging Face weights directly into Drive on a low-cost CPU runtime (~0.07–0.26 CU/hr instead of burning A100 CU), and stops that VM after Drive has confirmed the upload.
  - **Stage-to-NVMe vs Direct-Drive**: Toggle between fast-copying model weights to local VM NVMe (`/content/models`) for optimal load/inference speed or streaming directly from Google Drive FUSE.

## 4. Chat, Attachments & Online Providers

- `chat.py` answers with the engine on the VM or with a provider. It turns stored messages into the format of llama.cpp, vLLM, OpenAI-compatible APIs or Anthropic's Messages API.
- What a model accepts comes from llama.cpp's `/props`, a model's `config.json` (vLLM) or the provider's model list. Where a provider does not say, the model's name decides.
- `attachments.py` converts files on arrival with the tools macOS ships: images to PNG or JPEG of at most 2048 px, audio to 16 kHz WAV (MP3 is kept), documents to text. They are stored in `~/.collabchat/attachments` and deleted with their message. They travel inside each request; llama-server keeps them in memory only (checked on a VM: no file contained the image).
- `providers.py` keeps API keys in the Keychain (service `CollabChat`). They are never in the database or logs, and the UI cannot read them back. A key is only sent over https, except to addresses on the local network.
- When a provider rejects an optional setting such as `temperature`, the request is repeated without it.
- Replies have no length limit unless the user sets one; they end when the model is done or its context is full. For llama.cpp, thinking gets at most half of the free room (`thinking_budget_tokens`), so it cannot use up the answer's share. `metrics.cut_off` says why a reply ended early.
- A model that never closes its thinking has its answer in `reasoning_content`; `chat.py` then shows that as the answer.
- Discover's categories come from `hf_hub.py`. Hugging Face has labels for "Reads images" only; tools and thinking are read from the chat template, coding from the name. A search by name also lists image models, marked as not runnable unless they are in `image_models.py`.
- `image_models.image_note` recognizes models that only help an image model (prompt writers, text encoders) by repository name and tags. Prompt writers get no tools and do not think.

### Web tools (`web_tools.py`)

- With web access on (`params.web_access`, the default), the model gets `web_search` (the `ddgs` library, no API key) and `open_page`. Both run on the Mac. `chat.py` repeats the request with the results, up to 10 rounds and 12 steps. Steps are stored with the message (`steps_json`); page text is not, and is not sent again.
- Results may fill half of the free context. Long pages come in parts.
- A web page can contain orders for the model. So `open_page` opens only addresses from the user, a search or an opened page, which keeps a page from sending chat text to an address it makes up. Addresses on this Mac or its network are refused, also after a redirect, and the connection goes to the address that was checked.
- A server that rejects tools gets the request again without them, and the chat says so.
- Claude's thinking blocks go back unchanged with the results, as its API requires. Gemini's extra call fields are kept for the same reason.

## 5. AI Agents

```
Claude Desktop / Antigravity / Claude Code
   │ MCP over stdio
mcp_server.py (one process per agent, no Colab access of its own)
   │ HTTP to the address in ~/.collabchat/address.json
agent_api.py → agent_actions.py (checks and describes the request) → agents.py (asks the user, runs it)
```

- The bridge opens CollabChat when it is not running. It runs from the Python inside the app, so agents need no setup of their own.
- A call returns after at most 45 seconds. When the user or the VM needs longer, it returns a `call_id` and the agent continues with `wait_for_result`. Unanswered requests expire after 10 minutes.
- `agent_clients.py` adds one entry to the other app's MCP settings and leaves everything else in that file as it was.
- Approval covers what comes in through this bridge. It cannot stop an agent that has its own terminal on this Mac from using the `colab` command.
- The local server also answers in Anthropic's format (`/v1/messages`), so Claude Code can run on the loaded model.

## 6. Recommendations

- `model_shape.py` reads the GGUF header or `config.json` with a range request: layers, attention heads, sliding windows, shared and recurrent layers.
- `model_plan.py` turns that into memory per token of context, and from there the longest context for each version, GPU and cache precision. A per-layer lookup table (Qwen4, Gemma 4) never goes to the GPU, so its size is read from the file's list of tensors, left out, and kept in SQLite because the list lies about 11 MB into the file.
- A recommendation is the cheapest GPU that reaches the context of the purpose (chat 16K, agents 64K, documents 128K) at a usable speed, with the best version that fits there.

## 7. macOS App

- `scripts/build-mac.sh` copies a standalone Python 3.13, installs the locked runtime dependencies, compiles them, and packs everything into `CollabChat.app`. The signature is ad-hoc.
- The UI is served from `app://collabchat` with a strict Content-Security-Policy. The sidecar rejects requests from any other web origin.
- `electron/backend.cjs` starts the sidecar on a free port and waits for its health check. The sidecar ends by itself when the app is gone.
- Quitting asks what to do while a VM is running, because an unwatched VM keeps using compute units.
- App data is in `~/.collabchat` (readable only by the user); logs are in `~/Library/Logs/CollabChat`.

/** Runs the Python backend as a child process and talks to it. */
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const fs = require("node:fs");
const net = require("node:net");
const path = require("node:path");

const HOST = "127.0.0.1";
const START_TIMEOUT_MS = 60_000;
// Shutdown may still have to stop a download VM, which waits for Google Drive.
const STOP_TIMEOUT_MS = 180_000;

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms).unref());
}

/** `preferred` when free, else any free port. */
async function findPort(preferred) {
  for (const port of [preferred, 0]) {
    const server = net.createServer();
    try {
      server.listen(port, HOST);
      await once(server, "listening");
      const chosen = server.address().port;
      server.close();
      await once(server, "close");
      return chosen;
    } catch (err) {
      if (err.code !== "EADDRINUSE") throw err;
    }
  }
  throw new Error("No free local port.");
}

class Backend {
  /** @param {{python: string, cwd: string, logFile: string, onCrash: (code: number|null) => void}} options */
  constructor(options) {
    this.options = options;
    this.child = null;
    this.url = "";
    this.stopping = false;
  }

  async start() {
    const { python, cwd, logFile, onCrash } = this.options;
    const port = await findPort(Number(process.env.COLLABCHAT_PORT || 8765));
    this.url = `http://${HOST}:${port}`;
    this.stopping = false;

    fs.mkdirSync(path.dirname(logFile), { recursive: true });
    const log = fs.openSync(logFile, "w", 0o600);
    const child = spawn(
      python,
      [
        ...["-m", "uvicorn", "collabchat_backend.main:app"],
        ...["--host", HOST, "--port", String(port), "--no-access-log"],
        // The window keeps an event stream open, which would otherwise hold up shutdown.
        ...["--timeout-graceful-shutdown", "3"],
      ],
      {
        cwd,
        env: {
          ...process.env,
          COLLABCHAT_PORT: String(port),
          COLLABCHAT_PARENT_PID: String(process.pid),
          PYTHONUNBUFFERED: "1",
          // Writing .pyc files into the app would break its code signature.
          PYTHONDONTWRITEBYTECODE: "1",
          // Finder starts apps with a minimal PATH; ssh and ssh-keygen live here.
          PATH: `${process.env.PATH || ""}:/usr/bin:/bin:/usr/sbin:/sbin`,
        },
        stdio: ["ignore", log, log],
      }
    );
    fs.closeSync(log);
    this.child = child;

    let failure = null;
    let ready = false;
    child.once("error", (err) => {
      failure = err;
      if (this.child === child) this.child = null;
    });
    child.once("exit", (code) => {
      failure ??= new Error(`The service exited with code ${code}.`);
      if (this.child === child) this.child = null;
      if (ready && !this.stopping) onCrash(code);
    });

    const deadline = Date.now() + START_TIMEOUT_MS;
    while (Date.now() < deadline) {
      if (failure) throw failure;
      try {
        const health = await this.request("/api/health", { timeoutMs: 1500 });
        if (health.status === "ok" && health.backend_port === port) {
          ready = true;
          return;
        }
      } catch {
        // Not listening yet.
      }
      await new Promise((resolve) => setTimeout(resolve, 200));
    }
    await this.stop(5000);
    throw new Error("The service did not start in time.");
  }

  /** Calls the backend and returns the JSON body. Throws with the backend's own message. */
  async request(route, { method = "GET", timeoutMs = 10_000 } = {}) {
    const res = await fetch(`${this.url}${route}`, {
      method,
      signal: AbortSignal.timeout(timeoutMs),
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
    return body;
  }

  async stop(timeoutMs = STOP_TIMEOUT_MS) {
    const child = this.child;
    if (!child) return;
    this.stopping = true;
    const exited = once(child, "exit");
    child.kill("SIGTERM");
    if ((await Promise.race([exited, delay(timeoutMs)])) === undefined) {
      child.kill("SIGKILL");
      await exited;
    }
  }
}

module.exports = { Backend, findPort };

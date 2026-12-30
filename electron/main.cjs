const { app, BrowserWindow, Menu, dialog, ipcMain, shell } = require("electron");
const { spawn } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const BACKEND_HOST = "127.0.0.1";
const BACKEND_PORT = Number(process.env.COLLABCHAT_PORT || 8765);
const BACKEND_URL = `http://${BACKEND_HOST}:${BACKEND_PORT}`;
const DEV_UI_URL = process.env.COLLABCHAT_DEV_URL || "http://127.0.0.1:5173";
const IS_DEV = process.env.COLLABCHAT_DEV === "1";

let mainWindow = null;
let backendProcess = null;
let quitConfirmed = false;
let isCheckingQuit = false;

function resolveBackendDir() {
  if (app.isPackaged) {
    return path.join(process.resourcesPath, "backend");
  }
  return path.resolve(__dirname, "..", "backend");
}

function resolveRendererEntry() {
  if (app.isPackaged) {
    return path.join(app.getAppPath(), "renderer", "index.html");
  }
  return path.resolve(__dirname, "..", "frontend", "dist", "index.html");
}

async function fetchJsonWithTimeout(url, options = {}, timeoutMs = 2500) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...options, signal: controller.signal });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

async function isBackendHealthy() {
  try {
    const health = await fetchJsonWithTimeout(`${BACKEND_URL}/api/health`, {}, 1500);
    return health && health.status === "ok";
  } catch {
    return false;
  }
}

function startBackendSidecar() {
  if (backendProcess) return;
  const backendDir = resolveBackendDir();
  const venvUvicorn = path.join(backendDir, ".venv", "bin", "uvicorn");

  let cmd = "uv";
  let args = [
    "run",
    "--project",
    backendDir,
    "uvicorn",
    "collabchat_backend.main:app",
    "--host",
    BACKEND_HOST,
    "--port",
    String(BACKEND_PORT),
  ];

  if (fs.existsSync(venvUvicorn)) {
    cmd = venvUvicorn;
    args = [
      "collabchat_backend.main:app",
      "--host",
      BACKEND_HOST,
      "--port",
      String(BACKEND_PORT),
    ];
  }

  backendProcess = spawn(cmd, args, {
    cwd: backendDir,
    env: {
      ...process.env,
      PYTHONUNBUFFERED: "1",
    },
    stdio: ["ignore", "pipe", "pipe"],
  });

  backendProcess.stdout?.on("data", (chunk) => {
    process.stdout.write(`[backend] ${chunk}`);
  });

  backendProcess.stderr?.on("data", (chunk) => {
    process.stderr.write(`[backend] ${chunk}`);
  });

  backendProcess.on("exit", (code) => {
    console.log(`[electron] Backend process exited with code ${code}`);
    backendProcess = null;
  });
}

async function waitForBackendReady(maxWaitMs = 30000) {
  const start = Date.now();
  while (Date.now() - start < maxWaitMs) {
    if (await isBackendHealthy()) {
      return true;
    }
    await new Promise((r) => setTimeout(r, 350));
  }
  return false;
}

function stopBackendSidecar() {
  if (!backendProcess) return;
  const proc = backendProcess;
  backendProcess = null;
  try {
    proc.kill("SIGTERM");
    setTimeout(() => {
      try {
        if (!proc.killed) proc.kill("SIGKILL");
      } catch {
        // Already exited
      }
    }, 2500);
  } catch {
    // Ignore errors on shutdown
  }
}

function getSplashHtml() {
  return `<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    html, body {
      margin: 0;
      height: 100%;
      background: #0F172A;
      color: #F8FAFC;
      font-family: -apple-system, BlinkMacSystemFont, "IBM Plex Sans", sans-serif;
      display: flex;
      align-items: center;
      justify-content: center;
      -webkit-app-region: drag;
      user-select: none;
    }
    .wrap {
      text-align: center;
    }
    .badge {
      width: 52px;
      height: 52px;
      margin: 0 auto 16px;
      border-radius: 14px;
      background: rgba(34, 197, 94, 0.14);
      border: 1px solid rgba(34, 197, 94, 0.45);
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .spinner {
      width: 22px;
      height: 22px;
      border: 2.5px solid rgba(34, 197, 94, 0.25);
      border-top-color: #22C55E;
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
    }
    .title {
      font-size: 16px;
      font-weight: 600;
      letter-spacing: -0.01em;
    }
    .sub {
      margin-top: 6px;
      font-size: 12px;
      color: #94A3B8;
      font-family: ui-monospace, Menlo, monospace;
    }
    @keyframes spin {
      to { transform: rotate(360deg); }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="badge"><div class="spinner"></div></div>
    <div class="title">CollabChat</div>
    <div class="sub">Starting local Colab GPU studio sidecar...</div>
  </div>
</body>
</html>`;
}

function buildMacMenu() {
  const isMac = process.platform === "darwin";
  const template = [
    ...(isMac
      ? [
          {
            label: app.name,
            submenu: [
              { role: "about" },
              { type: "separator" },
              { role: "services" },
              { type: "separator" },
              { role: "hide" },
              { role: "hideOthers" },
              { role: "unhide" },
              { type: "separator" },
              { role: "quit" },
            ],
          },
        ]
      : []),
    {
      label: "Edit",
      submenu: [
        { role: "undo" },
        { role: "redo" },
        { type: "separator" },
        { role: "cut" },
        { role: "copy" },
        { role: "paste" },
        { role: "selectAll" },
      ],
    },
    {
      label: "View",
      submenu: [
        { role: "reload" },
        { role: "forceReload" },
        { role: "toggleDevTools" },
        { type: "separator" },
        { role: "resetZoom" },
        { role: "zoomIn" },
        { role: "zoomOut" },
        { type: "separator" },
        { role: "togglefullscreen" },
      ],
    },
    {
      label: "Window",
      submenu: [
        { role: "minimize" },
        { role: "zoom" },
        ...(isMac ? [{ type: "separator" }, { role: "front" }] : [{ role: "close" }]),
      ],
    },
    {
      role: "help",
      submenu: [
        {
          label: "CollabChat Repository",
          click: () => {
            void shell.openExternal("https://github.com/nauvalrajwaa/CollabChat");
          },
        },
      ],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

async function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 1080,
    minHeight: 700,
    backgroundColor: "#0F172A",
    titleBarStyle: "hiddenInset",
    trafficLightPosition: { x: 14, y: 15 },
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  await mainWindow.loadURL(
    `data:text/html;charset=utf-8,${encodeURIComponent(getSplashHtml())}`
  );

  const alreadyRunning = await isBackendHealthy();
  if (!alreadyRunning) {
    startBackendSidecar();
    const ready = await waitForBackendReady(30000);
    if (!ready) {
      dialog.showErrorBox(
        "CollabChat Backend Failed to Start",
        "Timed out waiting for the local Python FastAPI backend on http://127.0.0.1:8765."
      );
    }
  }

  if (IS_DEV) {
    await mainWindow.loadURL(DEV_UI_URL);
  } else {
    const distEntry = resolveRendererEntry();
    if (fs.existsSync(distEntry)) {
      await mainWindow.loadFile(distEntry);
    } else {
      await mainWindow.loadURL(DEV_UI_URL);
    }
  }

  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

ipcMain.handle("collabchat:open-external", async (_event, url) => {
  if (typeof url !== "string") {
    throw new Error("Invalid URL");
  }
  const parsed = new URL(url);
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("Disallowed URL protocol");
  }
  await shell.openExternal(parsed.toString());
});

app.whenReady().then(() => {
  buildMacMenu();
  void createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      void createWindow();
    }
  });
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});

app.on("before-quit", (event) => {
  if (quitConfirmed || isCheckingQuit) return;

  event.preventDefault();
  isCheckingQuit = true;

  (async () => {
    try {
      const data = await fetchJsonWithTimeout(
        `${BACKEND_URL}/api/colab/sessions`,
        {},
        2000
      );
      const sessions = Array.isArray(data?.sessions) ? data.sessions : [];

      if (sessions.length > 0) {
        const result = await dialog.showMessageBox(mainWindow || undefined, {
          type: "warning",
          title: "Active Colab GPU VMs Running",
          message: `${sessions.length} Google Colab VM session(s) are still active and burning Compute Units.`,
          detail:
            "Stopping active VMs before quitting protects your Colab Compute Units balance.",
          buttons: [
            "Stop All VMs & Quit",
            "Keep VMs Running & Quit",
            "Cancel",
          ],
          defaultId: 0,
          cancelId: 2,
        });

        if (result.response === 2) {
          isCheckingQuit = false;
          return;
        }
        if (result.response === 0) {
          try {
            await fetchJsonWithTimeout(
              `${BACKEND_URL}/api/colab/sessions/stop-all`,
              { method: "POST" },
              8000
            );
          } catch (err) {
            console.error("[electron] Failed to stop all sessions on quit:", err);
          }
        }
      }
    } catch {
      // Backend unreachable or no sessions — proceed with quit
    }

    quitConfirmed = true;
    stopBackendSidecar();
    app.quit();
  })();
});

app.on("will-quit", () => {
  stopBackendSidecar();
});

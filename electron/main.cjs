const { app, BrowserWindow, Menu, dialog, ipcMain, net, protocol, shell } = require("electron");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { Backend } = require("./backend.cjs");

const APP_ORIGIN = "app://collabchat";
const DEV_UI_URL = process.env.COLLABCHAT_DEV_URL || "http://127.0.0.1:5173";
const IS_DEV = process.env.COLLABCHAT_DEV === "1" && !app.isPackaged;
// Uploads to Google Drive have to finish before a VM can go.
const STOP_VMS_TIMEOUT_MS = 300_000;

const root = path.resolve(__dirname, "..");
const paths = app.isPackaged
  ? {
      python: path.join(process.resourcesPath, "python", "bin", "python3"),
      backend: path.join(process.resourcesPath, "backend"),
      renderer: path.join(app.getAppPath(), "renderer"),
    }
  : {
      python: path.join(root, "backend", ".venv", "bin", "python"),
      backend: path.join(root, "backend"),
      renderer: path.join(root, "frontend", "dist"),
    };

let mainWindow = null;
/** @type {Backend | null} */
let backend = null;
/** "running", "asking" (quit dialog or VM shutdown in progress), or "done". */
let quitState = "running";

protocol.registerSchemesAsPrivileged([
  { scheme: "app", privileges: { standard: true, secure: true, supportFetchAPI: true } },
]);

function backendUrl() {
  // In dev mode the backend is started separately, with reload.
  return backend?.url || "http://127.0.0.1:8765";
}

function uiUrl() {
  return IS_DEV ? DEV_UI_URL : `${APP_ORIGIN}/`;
}

function contentSecurityPolicy() {
  return [
    "default-src 'self'",
    `connect-src 'self' ${backendUrl()}`,
    "style-src 'self' 'unsafe-inline'",
    `img-src 'self' data: blob: ${backendUrl()}`,
    `media-src 'self' blob: ${backendUrl()}`,
    "font-src 'self' data:",
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'none'",
    "frame-ancestors 'none'",
  ].join("; ");
}

/** Serves the built UI. A real origin (unlike file://) lets the backend accept only this app. */
function serveRenderer() {
  protocol.handle("app", async (request) => {
    const { host, pathname } = new URL(request.url);
    const file = path.normalize(
      path.join(paths.renderer, pathname === "/" ? "index.html" : decodeURIComponent(pathname))
    );
    if (host !== "collabchat" || !file.startsWith(paths.renderer + path.sep)) {
      return new Response("Not found", { status: 404 });
    }
    const res = await net.fetch(pathToFileURL(file).toString());
    const headers = new Headers(res.headers);
    headers.set("Content-Security-Policy", contentSecurityPolicy());
    return new Response(res.body, { status: res.status, headers });
  });
}

async function openExternal(url) {
  const { protocol: scheme, href } = new URL(String(url));
  if (scheme !== "https:" && scheme !== "http:") throw new Error("Only web links can be opened.");
  await shell.openExternal(href);
}

/** Shows a question as a sheet on the window, or on its own while there is no window. */
function ask(options) {
  if (!mainWindow) return dialog.showMessageBox(options);
  mainWindow.show();
  return dialog.showMessageBox(mainWindow, options);
}

function page(text) {
  return `data:text/html;charset=utf-8,${encodeURIComponent(`<!doctype html><meta charset="utf-8">
<style>
  html{color-scheme:dark;height:100%;background:#1c1c1e;color:#a0a0a9;font:13px -apple-system;-webkit-app-region:drag;user-select:none}
  body{height:100%;margin:0;display:flex;align-items:center;justify-content:center}
</style><body>${text}</body>`)}`;
}

function buildMenu() {
  const openSettings = () => mainWindow?.webContents.send("collabchat:open-settings");
  const devItems = [{ role: "reload" }, { role: "toggleDevTools" }, { type: "separator" }];
  Menu.setApplicationMenu(
    Menu.buildFromTemplate([
      {
        label: app.name,
        submenu: [
          { role: "about" },
          { type: "separator" },
          { label: "Settings…", accelerator: "Cmd+,", click: openSettings },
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
      { role: "editMenu" },
      {
        label: "View",
        submenu: [
          ...(app.isPackaged ? [] : devItems),
          { role: "resetZoom" },
          { role: "zoomIn" },
          { role: "zoomOut" },
          { type: "separator" },
          { role: "togglefullscreen" },
        ],
      },
      { role: "windowMenu" },
      {
        role: "help",
        submenu: [
          {
            label: "CollabChat on GitHub",
            click: () => void openExternal("https://github.com/nauvalrajwaa/CollabChat"),
          },
          {
            label: "Show Log File",
            click: () => shell.showItemInFolder(path.join(app.getPath("logs"), "backend.log")),
          },
        ],
      },
    ])
  );
}

/** Starts the backend, letting the user retry. Resolves to false when they give up. */
async function startBackend() {
  for (;;) {
    try {
      await backend.start();
      return true;
    } catch (err) {
      const { response } = await ask({
        type: "error",
        message: "CollabChat could not start its local service",
        detail: `${err.message}\n\nDetails are in the log file.`,
        buttons: ["Try Again", "Show Log", "Quit"],
        cancelId: 2,
      });
      if (response === 1) shell.showItemInFolder(backend.options.logFile);
      if (response === 2) return false;
    }
  }
}

async function onBackendCrash(code) {
  if (quitState === "done") return;
  const { response } = await ask({
    type: "error",
    message: "CollabChat's local service stopped",
    detail: `Exit code ${code}. A running Colab VM keeps using compute units until it is stopped, so restart the service to check.`,
    buttons: ["Restart", "Quit"],
    cancelId: 1,
  });
  if (response === 0 && (await startBackend())) {
    // The port may differ, and the page learns it only when the window is created.
    const old = mainWindow;
    await createWindow();
    old?.destroy();
  } else {
    finishQuit();
  }
}

async function createWindow() {
  const window = new BrowserWindow({
    width: 1280,
    height: 840,
    minWidth: 960,
    minHeight: 620,
    backgroundColor: "#1c1c1e",
    titleBarStyle: "hiddenInset",
    trafficLightPosition: { x: 15, y: 15 },
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      additionalArguments: [`--collabchat-backend=${backendUrl()}`],
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  mainWindow = window;

  window.webContents.setWindowOpenHandler(({ url }) => {
    openExternal(url).catch((err) => console.error("Link not opened:", err.message));
    return { action: "deny" };
  });
  window.webContents.on("will-navigate", (event, url) => {
    if (!url.startsWith(uiUrl())) event.preventDefault();
  });
  // Closing the only window quits, and quitting asks about running VMs first.
  window.on("close", (event) => {
    if (quitState !== "done" && window === mainWindow) {
      event.preventDefault();
      app.quit();
    }
  });
  window.webContents.session.setPermissionRequestHandler((_contents, permission, allow) =>
    allow(permission === "clipboard-sanitized-write")
  );

  await window.loadURL(uiUrl());
}

function finishQuit() {
  quitState = "done";
  app.quit();
}

/** Lists running VMs. Throws when Google cannot be asked. */
async function runningVms() {
  const res = await fetch(`${backendUrl()}/api/colab/sessions`, { signal: AbortSignal.timeout(15_000) });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()).sessions;
}

async function stopVms() {
  const res = await fetch(`${backendUrl()}/api/colab/sessions/stop-all`, {
    method: "POST",
    signal: AbortSignal.timeout(STOP_VMS_TIMEOUT_MS),
  });
  if (!res.ok) throw new Error((await res.json()).detail || `HTTP ${res.status}`);
}

/** Returns false when the user cancelled. */
async function confirmQuit() {
  if (!IS_DEV && !backend?.child) return true;
  let sessions;
  try {
    sessions = await runningVms();
  } catch (err) {
    const { response } = await ask({
      type: "warning",
      message: "Could not check for running Colab VMs",
      detail: `${err.message}\n\nIf one is running, it keeps using compute units after you quit. You can check at colab.research.google.com.`,
      buttons: ["Cancel", "Quit Anyway"],
      defaultId: 0,
      cancelId: 0,
    });
    return response === 1;
  }
  if (sessions.length === 0) return true;

  const many = sessions.length > 1;
  const { response } = await ask({
    type: "warning",
    message: many ? `${sessions.length} Colab VMs are running` : "A Colab VM is running",
    detail: many
      ? "They use compute units until stopped, and CollabChat cannot stop them when idle once you quit."
      : "It uses compute units until stopped, and CollabChat cannot stop it when idle once you quit.",
    buttons: [many ? "Stop VMs and Quit" : "Stop VM and Quit", "Cancel", "Leave Running and Quit"],
    defaultId: 0,
    cancelId: 1,
  });
  if (response === 1) return false;
  if (response === 2) return true;

  await mainWindow?.loadURL(page("Stopping Colab and finishing uploads to Google Drive…"));
  try {
    await stopVms();
    return true;
  } catch (err) {
    const { response: next } = await ask({
      type: "error",
      message: "A Colab VM may still be running",
      detail: `${err.message}\n\nStop it from CollabChat, or at colab.research.google.com.`,
      buttons: ["Back to CollabChat", "Quit Anyway"],
      defaultId: 0,
      cancelId: 0,
    });
    if (next === 1) return true;
    await mainWindow?.loadURL(uiUrl());
    return false;
  }
}

app.on("before-quit", (event) => {
  if (quitState === "done") return;
  event.preventDefault();
  if (quitState === "asking") return;
  quitState = "asking";
  confirmQuit()
    .then(async (ok) => {
      if (!ok) {
        quitState = "running";
        return;
      }
      await backend?.stop();
      finishQuit();
    })
    .catch((err) => {
      console.error("Quit failed:", err);
      quitState = "running";
    });
});

app.on("second-instance", () => {
  if (mainWindow?.isMinimized()) mainWindow.restore();
  mainWindow?.focus();
});

ipcMain.handle("collabchat:open-external", (_event, url) => openExternal(url));

/** An agent waits for an answer while the user is probably in another app. */
ipcMain.handle("collabchat:request-attention", () => {
  if (!mainWindow || mainWindow.isFocused()) return;
  if (mainWindow.isMinimized()) mainWindow.restore();
  // Without focus: a key meant for the other app must not land on a button here.
  mainWindow.showInactive();
  mainWindow.moveTop();
  app.dock?.bounce("critical");
});

async function main() {
  await app.whenReady();
  buildMenu();
  if (!IS_DEV) {
    serveRenderer();
    backend = new Backend({
      python: paths.python,
      cwd: paths.backend,
      logFile: path.join(app.getPath("logs"), "backend.log"),
      onCrash: (code) => void onBackendCrash(code),
    });
    if (!(await startBackend())) {
      finishQuit();
      return;
    }
  }
  await createWindow();
}

if (app.requestSingleInstanceLock()) {
  main().catch((err) => {
    dialog.showErrorBox("CollabChat could not start", err.message);
    finishQuit();
  });
} else {
  finishQuit();
}

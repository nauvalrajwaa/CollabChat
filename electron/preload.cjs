const { contextBridge, ipcRenderer } = require("electron");

const BACKEND_URL = process.env.COLLABCHAT_BACKEND_URL || "http://127.0.0.1:8765";

contextBridge.exposeInMainWorld("collabChatDesktop", {
  backendUrl: BACKEND_URL,
  platform: process.platform,
  appVersion: process.env.npm_package_version || "0.1.0",
  isElectron: true,
  openExternal: (url) => {
    if (typeof url !== "string") {
      return Promise.reject(new Error("URL must be a string"));
    }
    let parsed;
    try {
      parsed = new URL(url);
    } catch {
      return Promise.reject(new Error("Invalid URL"));
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return Promise.reject(new Error("Only http:// and https:// URLs are allowed"));
    }
    return ipcRenderer.invoke("collabchat:open-external", parsed.toString());
  },
});

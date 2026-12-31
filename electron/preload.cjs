const { contextBridge, ipcRenderer } = require("electron");

const BACKEND_ARG = "--collabchat-backend=";
const backendArg = process.argv.find((arg) => arg.startsWith(BACKEND_ARG));

contextBridge.exposeInMainWorld("collabChatDesktop", {
  backendUrl: backendArg ? backendArg.slice(BACKEND_ARG.length) : "http://127.0.0.1:8765",
  // The main process checks the URL; it is the side that opens it.
  openExternal: (url) => ipcRenderer.invoke("collabchat:open-external", url),
  requestAttention: () => ipcRenderer.invoke("collabchat:request-attention"),
  onOpenSettings: (callback) => {
    const listener = () => callback();
    ipcRenderer.on("collabchat:open-settings", listener);
    return () => ipcRenderer.removeListener("collabchat:open-settings", listener);
  },
});

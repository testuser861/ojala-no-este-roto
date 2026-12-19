const { app, BrowserWindow } = require('electron');
const path = require('node:path');
const { spawn } = require('node:child_process');

let serverProc = null;
const PORT = 4173;

function createWindow() {
  const win = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 960,
    minHeight: 600,
    title: 'Caldas: Zona Sur',
    autoHideMenuBar: true,
    backgroundColor: '#0b0f14',
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
    },
  });
  win.loadURL(`http://127.0.0.1:${PORT}/`);
}

app.whenReady().then(() => {
  const serverScript = path.join(__dirname, '..', 'iniciar-local.mjs');
  serverProc = spawn(process.execPath, [serverScript], {
    env: { ...process.env, PORT: String(PORT), NO_OPEN: '1' },
    stdio: 'ignore',
  });
  setTimeout(createWindow, 600);
});

app.on('window-all-closed', () => {
  if (serverProc) {
    serverProc.kill();
    serverProc = null;
  }
  if (process.platform !== 'darwin') app.quit();
});

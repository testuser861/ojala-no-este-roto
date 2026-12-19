import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { exec } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 4173;
const HOST = '127.0.0.1';
const DIST_DIR = path.join(__dirname, 'dist');
const RADIO_DIR = path.join(__dirname, 'Radio');

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.ico': 'image/x-icon',
  '.mp3': 'audio/mpeg',
  '.wav': 'audio/wav',
  '.ogg': 'audio/ogg',
  '.m4a': 'audio/mp4',
  '.lrc': 'text/plain; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
};

function scanRadioStations() {
  if (!fs.existsSync(RADIO_DIR)) {
    return { stations: [] };
  }
  const stationEntries = fs
    .readdirSync(RADIO_DIR, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .sort((a, b) => a.name.localeCompare(b.name, 'es', { numeric: true }));

  const stations = [];
  for (const stationDir of stationEntries) {
    const stationId = stationDir.name;
    const stationPath = path.join(RADIO_DIR, stationId);
    const trackEntries = fs
      .readdirSync(stationPath, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .sort((a, b) => a.name.localeCompare(b.name, 'es', { numeric: true }));

    const tracks = [];
    for (const trackDir of trackEntries) {
      const folderName = trackDir.name;
      const trackPath = path.join(stationPath, folderName);
      const files = fs.readdirSync(trackPath);
      const audioFile = files.find((f) => /\.(mp3|wav|ogg|m4a)$/i.test(f));
      if (!audioFile) continue;
      const coverFile = files.find((f) => /^cover\.(jpeg|jpg|png|webp)$/i.test(f)) || null;
      const subFile = files.find((f) => /\.(lrc|srt|vtt)$/i.test(f)) || null;
      const title = audioFile.replace(/\.[^.]+$/, '');
      const enc = (s) => encodeURIComponent(s);
      tracks.push({
        id: `${stationId}/${folderName}`,
        folderName,
        title,
        audioFileName: audioFile,
        audioUrl: `/Radio/${enc(stationId)}/${enc(folderName)}/${enc(audioFile)}`,
        coverUrl: coverFile ? `/Radio/${enc(stationId)}/${enc(folderName)}/${enc(coverFile)}` : null,
        subtitleUrl: subFile ? `/Radio/${enc(stationId)}/${enc(folderName)}/${enc(subFile)}` : null,
      });
    }
    if (tracks.length > 0) {
      stations.push({ id: stationId, name: stationId, tracks });
    }
  }
  return { stations };
}

function safeResolve(baseDir, relPath) {
  const decoded = decodeURIComponent(relPath.split('?')[0] || '/');
  const normalized = path.normalize(decoded).replace(/^(\.\.[/\\])+/, '');
  const full = path.join(baseDir, normalized);
  if (!full.startsWith(baseDir + path.sep) && full !== baseDir) {
    return null;
  }
  return full;
}

function sendFileWithRange(req, res, filePath) {
  const stat = fs.statSync(filePath);
  const ext = path.extname(filePath).toLowerCase();
  const contentType = MIME_TYPES[ext] || 'application/octet-stream';
  const total = stat.size;
  const range = req.headers.range;

  res.setHeader('Accept-Ranges', 'bytes');
  res.setHeader('Content-Type', contentType);
  if (ext === '.html') {
    res.setHeader('Cache-Control', 'no-cache');
  } else if (filePath.includes(`${path.sep}assets${path.sep}`)) {
    res.setHeader('Cache-Control', 'public, max-age=31536000, immutable');
  } else {
    res.setHeader('Cache-Control', 'public, max-age=3600');
  }

  if (range) {
    const match = /^bytes=(\d*)-(\d*)$/.exec(range);
    if (!match) {
      res.writeHead(416, { 'Content-Range': `bytes */${total}` });
      res.end();
      return;
    }
    const start = match[1] ? Number(match[1]) : 0;
    const end = match[2] ? Math.min(total - 1, Number(match[2])) : total - 1;
    if (start > end || start >= total) {
      res.writeHead(416, { 'Content-Range': `bytes */${total}` });
      res.end();
      return;
    }
    res.writeHead(206, {
      'Content-Range': `bytes ${start}-${end}/${total}`,
      'Content-Length': end - start + 1,
    });
    if (req.method === 'HEAD') {
      res.end();
      return;
    }
    fs.createReadStream(filePath, { start, end }).pipe(res);
    return;
  }

  res.writeHead(200, { 'Content-Length': total });
  if (req.method === 'HEAD') {
    res.end();
    return;
  }
  fs.createReadStream(filePath).pipe(res);
}

function openAppWindow(url) {
  if (process.env.NO_OPEN === '1') return;
  const plat = process.platform;
  if (plat === 'win32') {
    exec(`start "" msedge --app="${url}" || start "" chrome --app="${url}" || start "" "${url}"`);
  } else if (plat === 'darwin') {
    exec(`open "${url}"`);
  } else {
    exec(`xdg-open "${url}" >/dev/null 2>&1 || true`);
  }
}

const server = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];

  if (urlPath === '/api/health') {
    const body = JSON.stringify({ ok: true, mode: 'local' });
    res.writeHead(200, {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      'Content-Length': Buffer.byteLength(body),
    });
    res.end(req.method === 'HEAD' ? undefined : body);
    return;
  }

  if (urlPath === '/api/radio/stations') {
    const body = JSON.stringify(scanRadioStations());
    res.writeHead(200, {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-cache',
      'Content-Length': Buffer.byteLength(body),
    });
    res.end(req.method === 'HEAD' ? undefined : body);
    return;
  }

  if (urlPath.startsWith('/Radio/')) {
    const rel = urlPath.slice('/Radio/'.length);
    const radioFile = safeResolve(RADIO_DIR, rel);
    if (radioFile && fs.existsSync(radioFile) && fs.statSync(radioFile).isFile()) {
      sendFileWithRange(req, res, radioFile);
      return;
    }
    const distRadioFile = safeResolve(path.join(DIST_DIR, 'Radio'), rel);
    if (distRadioFile && fs.existsSync(distRadioFile) && fs.statSync(distRadioFile).isFile()) {
      sendFileWithRange(req, res, distRadioFile);
      return;
    }
    res.writeHead(404);
    res.end('Audio no encontrado');
    return;
  }

  const candidate = safeResolve(DIST_DIR, urlPath === '/' ? 'index.html' : urlPath);
  if (candidate && fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
    sendFileWithRange(req, res, candidate);
    return;
  }

  const indexPath = path.join(DIST_DIR, 'index.html');
  if (fs.existsSync(indexPath)) {
    sendFileWithRange(req, res, indexPath);
    return;
  }

  res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' });
  res.end('No se encontró dist/index.html');
});

server.listen(PORT, HOST, () => {
  const url = `http://${HOST}:${PORT}`;
  console.log('');
  console.log('====================================================');
  console.log('  Caldas: Zona Sur (Modo Local - Sin Rate Limit)');
  console.log(`  Abriendo: ${url}`);
  console.log('  Cierra esta ventana para salir del juego.');
  console.log('====================================================');
  console.log('');
  openAppWindow(url);
});

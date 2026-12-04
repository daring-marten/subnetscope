// capture-dashboard.mjs — drives chrome-headless-shell over CDP to screenshot
// the SubnetScope dashboard (full page, simulator section, anomalies section).
import { spawn } from 'node:child_process';
import { writeFileSync, mkdirSync } from 'node:fs';
import { get } from 'node:http';

const CHROME = process.env.HOME + '/.cache/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-linux64/chrome-headless-shell';
const DEBUG_PORT = 9227;
const PAGE_URL = 'http://127.0.0.1:8791/';
const OUT_DIR = new URL('./docs/screenshots/', import.meta.url).pathname;
mkdirSync(OUT_DIR, { recursive: true });

function httpJson(path) {
  return new Promise((resolve, reject) => {
    get({ host: '127.0.0.1', port: DEBUG_PORT, path }, (res) => {
      let body = '';
      res.on('data', (c) => { body += c; });
      res.on('end', () => { try { resolve(JSON.parse(body)); } catch (e) { reject(e); } });
    }).on('error', reject);
  });
}

async function waitForDebugger() {
  for (let i = 0; i < 80; i += 1) {
    try {
      const targets = await httpJson('/json/list');
      const page = targets.find((t) => t.type === 'page');
      if (page) return page.webSocketDebuggerUrl;
    } catch { /* not up yet */ }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error('chrome debugger never came up');
}

const chrome = spawn(CHROME, [
  '--headless', '--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage',
  `--remote-debugging-port=${DEBUG_PORT}`, '--window-size=1440,1000',
  '--hide-scrollbars', '--mute-audio', 'about:blank',
], { stdio: 'ignore' });

try {
  const wsUrl = await waitForDebugger();
  const ws = new WebSocket(wsUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve, { once: true });
    ws.addEventListener('error', reject, { once: true });
  });
  let nextId = 1;
  const pending = new Map();
  const errors = [];
  ws.addEventListener('message', (event) => {
    const msg = JSON.parse(event.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
    else if (msg.method === 'Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails?.exception?.description ?? 'exception');
  });
  const send = (method, params = {}) => new Promise((resolve) => {
    const id = nextId++;
    pending.set(id, resolve);
    ws.send(JSON.stringify({ id, method, params }));
  });
  const evaluate = async (expr) => {
    const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
    if (r.result?.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 400));
    return r.result?.result?.value;
  };
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  await send('Page.enable');
  await send('Runtime.enable');
  await send('Page.navigate', { url: PAGE_URL });
  // Wait until the dashboard's async loads + initial sim have settled.
  for (let i = 0; i < 60; i += 1) {
    const ready = await evaluate(`document.getElementById('st-block')?.textContent !== '—' && document.getElementById('k-gini')?.textContent !== '—' && document.querySelectorAll('#reg-body tr').length > 3 && document.getElementById('hp-tempo')?.textContent !== '—'`);
    if (ready) break;
    await sleep(500);
  }
  await sleep(800);

  // 1) Full page
  const layout = await send('Page.getLayoutMetrics');
  const { width, height } = layout.result.cssContentSize;
  let shot = await send('Page.captureScreenshot', {
    format: 'png', captureBeyondViewport: true,
    clip: { x: 0, y: 0, width, height, scale: 1 },
  });
  writeFileSync(OUT_DIR + 'dashboard.png', Buffer.from(shot.result.data, 'base64'));
  console.log('saved dashboard.png', width, 'x', height);

  // 2) Simulator section with cabal controls filled + sweep run
  await evaluate(`(() => {
    document.getElementById('in-cabal-v').value = '6,7';
    document.getElementById('in-cabal-m').value = '10,11';
    document.getElementById('sweep-btn').click();
    return true;
  })()`);
  await sleep(2500);
  const simY = await evaluate(`(() => { const el = [...document.querySelectorAll('h2')].find(h => h.textContent.includes('simulator')); el.scrollIntoView(); return window.scrollY; })()`);
  await sleep(400);
  shot = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(OUT_DIR + 'simulator.png', Buffer.from(shot.result.data, 'base64'));
  console.log('saved simulator.png at scrollY', simY);

  // 3) Anomalies section
  const anY = await evaluate(`(() => { const el = [...document.querySelectorAll('h2')].find(h => h.textContent.includes('anomalies')); el.scrollIntoView(); return window.scrollY; })()`);
  await sleep(400);
  shot = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(OUT_DIR + 'anomalies.png', Buffer.from(shot.result.data, 'base64'));
  console.log('saved anomalies.png at scrollY', anY);

  if (errors.length) console.log('page errors:', errors.slice(0, 5));
  ws.close();
} finally {
  chrome.kill('SIGKILL');
}

// Real HTTP and Chromium checks against the running local production frontend.
// Uses an installed browser and Node built-ins; downloads no browser or model.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const ui = 'http://127.0.0.1:3000';
const api = 'http://127.0.0.1:8000';
fs.mkdirSync(path.join(root, 'reports/audit'), {recursive: true});
const output = fs.mkdtempSync(path.join(root, 'reports/audit/browser_recipe_'));
const evidence = {started_utc: new Date().toISOString(), environment: process.env.SMOKE_ENVIRONMENT || 'local services', checks: {},
  limitation: 'Automated local browser check; physical webcam and human visual acceptance not validated.'};
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
async function until(action, label, timeout = 45000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    try { const value = await action(); if (value) return value; } catch { /* Startup/polling. */ }
    await pause(200);
  }
  throw new Error('Timeout: ' + label);
}
const pngSize = bytes => [bytes.readUInt32BE(16), bytes.readUInt32BE(20)];
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const source = fs.readFileSync(path.join(root, 'frontend/public/examples/sample1.png'));
const expected = JSON.parse(fs.readFileSync(path.join(root,
  'models/export/reviewed_selected_20261127/metadata.json'), 'utf8'));
async function post(endpoint, alpha, content = source, type = 'image/png') {
  const form = new FormData();
  form.append('file', new Blob([content], {type}), 'sample.png');
  if (alpha !== undefined) form.append('latent_alpha', String(alpha));
  return fetch(api + endpoint, {method: 'POST', body: form, signal: AbortSignal.timeout(45000)});
}

let browser, socket, sequence = 0;
const pending = new Map();
try {
  const health = await (await fetch(api + '/health')).json();
  assert.equal(health.model_ready, true);
  assert.equal(health.model_version, expected.model_version);
  evidence.health = health;
  const metadata = await (await fetch(api + '/model/metadata')).json();
  assert.equal(metadata.architecture, 'unet/resnet18_unet');
  evidence.metadata = metadata;
  evidence.checks.health_and_selected_model = 'passed';
  const prediction = await post('/predict');
  assert.equal(prediction.status, 200);
  const payload = await prediction.json();
  assert.deepEqual([payload.width, payload.height], pngSize(source));
  assert.equal(payload.model_version, expected.model_version);
  assert.deepEqual(pngSize(Buffer.from(payload.image_png_base64, 'base64')), pngSize(source));
  evidence.checks.predict_json = 'passed';
  const visualized = await post('/predict/visualize');
  assert.equal(visualized.status, 200);
  assert.match(visualized.headers.get('content-type'), /image\/png/);
  assert.ok(Number(visualized.headers.get('x-inference-latency-ms')) >= 0);
  assert.deepEqual(pngSize(Buffer.from(await visualized.arrayBuffer())), pngSize(source));
  evidence.checks.predict_png_and_dimensions = 'passed';
  assert.equal((await post('/predict', undefined, Buffer.from('invalid'), 'text/plain')).status, 400);
  assert.equal((await post('/predict', undefined, Buffer.from('invalid'))).status, 400);
  assert.equal((await post('/predict', 2)).status, 422);
  evidence.checks.invalid_uploads_and_latent_bounds = 'passed';
  if (health.latent_available) {
    const first = await post('/predict/visualize', 0);
    const second = await post('/predict/visualize', 1);
    assert.equal(first.status, 200); assert.equal(second.status, 200);
    const a = Buffer.from(await first.arrayBuffer()), b = Buffer.from(await second.arrayBuffer());
    assert.notEqual(hash(a), hash(b));
    evidence.checks.learned_latent_http_variation = 'passed';
  }
  const executable = [process.env.BROWSER_PATH,
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'].find(p => p && fs.existsSync(p));
  assert.ok(executable, 'An installed Chromium browser is required; no download attempted');
  const server = net.createServer();
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  await new Promise(resolve => server.close(resolve));
  browser = spawn(executable, ['--headless=new', '--disable-gpu', '--disable-extensions',
    '--disable-background-networking', '--no-first-run', '--no-default-browser-check',
    '--remote-debugging-address=127.0.0.1', `--remote-debugging-port=${port}`,
    `--user-data-dir=${path.join(output, 'browser_profile')}`, '--window-size=1440,1100', 'about:blank'],
  {windowsHide: true, stdio: 'ignore'});
  const tabs = await until(async () => {
    const response = await fetch(`http://127.0.0.1:${port}/json/list`);
    const pages = await response.json();
    return pages.find(p => p.type === 'page');
  }, 'browser startup');
  socket = new WebSocket(tabs.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {socket.onopen = resolve; socket.onerror = reject;});
  socket.onmessage = event => {
    const message = JSON.parse(event.data);
    const request = pending.get(message.id);
    if (request) {
      pending.delete(message.id);
      if (message.error) request.reject(new Error(JSON.stringify(message.error)));
      else request.resolve(message.result);
    }
  };
  const command = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++sequence;
    pending.set(id, {resolve, reject});
    socket.send(JSON.stringify({id, method, params}));
  });
  const evaluate = async expression => {
    const result = await command('Runtime.evaluate', {expression, awaitPromise: true, returnByValue: true});
    if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
    return result.result.value;
  };
  await command('Page.enable');
  await command('Page.navigate', {url: ui});
  await until(() => evaluate("document.querySelector('.status')?.textContent.includes('Modèle prêt')"), 'model ready in React');
  await evaluate("document.querySelector('.sampleButton').click()");
  await until(() => evaluate("[...document.querySelectorAll('button')].some(b => b.textContent === 'Coloriser' && !b.disabled)"), 'demo loaded');
  const colorize = async () => {
    const previous = await evaluate("document.querySelector('img.after')?.src || ''");
    await evaluate("[...document.querySelectorAll('button')].find(b => b.textContent === 'Coloriser').click()");
    return until(() => evaluate(`(() => {const image = document.querySelector('img.after'); return image && image.src !== ${JSON.stringify(previous)} && image.complete && image.naturalWidth > 0})()`), 'colorized output');
  };
  await colorize();
  evidence.checks.browser_demo_colorization = 'passed';
  await evaluate("(() => {const s=document.querySelector('[aria-label=\"Comparaison avant après\"]'); Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(s,'25');s.dispatchEvent(new Event('input',{bubbles:true}));s.dispatchEvent(new Event('change',{bubbles:true}));})()");
  await until(() => evaluate("document.querySelector('.comparison')?.style.getPropertyValue('--pos') === '25%'"), 'comparison slider');
  evidence.checks.browser_comparison_slider = 'passed';
  const dom = await command('DOM.getDocument');
  const input = await command('DOM.querySelector', {nodeId: dom.root.nodeId, selector: 'input[type=file]'});
  await command('DOM.setFileInputFiles', {nodeId: input.nodeId, files: [path.join(root, 'frontend/public/examples/sample2.png')]});
  await until(() => evaluate("!document.querySelector('img.after')"), 'upload replaces previous result');
  await colorize();
  evidence.checks.browser_file_upload = 'passed';
  if (health.latent_available) {
    await evaluate("document.querySelector('.latentControls input[type=checkbox]').click()");
    await until(() => evaluate("Boolean(document.getElementById('latent-alpha'))"), 'latent controls');
    await colorize();
    evidence.checks.browser_latent_colorization = 'passed';
  }
  const download = await evaluate("(async () => {const a=document.querySelector('a[download]'); const b=await (await fetch(a.href)).blob(); const bitmap=await createImageBitmap(b); return {name:a.download,width:bitmap.width,height:bitmap.height,type:b.type,bytes:b.size};})()");
  assert.equal(download.name, 'colorized.png'); assert.equal(download.type, 'image/png');
  assert.deepEqual([download.width, download.height], pngSize(fs.readFileSync(path.join(root, 'frontend/public/examples/sample2.png'))));
  evidence.download = download;
  evidence.checks.browser_download_png = 'passed';
  const latency = await evaluate("document.querySelector('.resultActions span')?.textContent");
  assert.match(latency, /ms \(serveur\).*ms \(client\)/);
  evidence.observed_ui_latency = latency;
  evidence.checks.browser_client_and_server_latency = 'passed';
  const screenshot = await command('Page.captureScreenshot', {format: 'png', captureBeyondViewport: true});
  fs.writeFileSync(path.join(output, 'application.png'), Buffer.from(screenshot.data, 'base64'));
  evidence.status = 'passed';
  await command('Browser.close');
} catch (error) {
  evidence.status = 'failed'; evidence.error = error.stack;
  process.exitCode = 1;
} finally {
  socket?.close();
  if (browser && browser.exitCode === null) browser.kill();
  evidence.finished_utc = new Date().toISOString();
  fs.writeFileSync(path.join(output, 'result.json'), JSON.stringify(evidence, null, 2));
  console.log(JSON.stringify({output, ...evidence}, null, 2));
}

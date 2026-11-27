// Read-only checks of the local MLflow UI, its assets and saved project run.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const base = new URL(process.argv[2] || 'http://127.0.0.1:5002');
assert.ok(['localhost', '127.0.0.1'].includes(base.hostname), 'Local tracking UI only');
const reviewed = JSON.parse(fs.readFileSync(path.join(root,
  'reports/audit/reviewed_evaluation_20261127/status.json'), 'utf8'));
const evidence = {observed_utc: new Date().toISOString(), base: base.href, checks: {}, assets: []};
try {
  let response;
  for (let attempt = 0; attempt < 60; attempt++) {
    try { response = await fetch(base, {signal: AbortSignal.timeout(2000)}); if (response.ok) break; }
    catch { /* Server startup. */ }
    await new Promise(resolve => setTimeout(resolve, 500));
  }
  assert.ok(response?.ok, 'MLflow UI did not start');
  const html = await response.text();
  const refs = [...html.matchAll(/(?:src|href)=["']([^"']+\.(?:js|css))["']/g)].map(m => new URL(m[1], base));
  assert.ok(refs.some(url => url.pathname.endsWith('.js')), 'No frontend JS bundle found');
  for (const url of refs.filter(url => url.origin === base.origin)) {
    const asset = await fetch(url, {method: 'HEAD', signal: AbortSignal.timeout(10000)});
    assert.ok(asset.ok);
    const type = asset.headers.get('content-type');
    assert.match(type, url.pathname.endsWith('.js') ? /(?:java|ecma)script/ : /text\/css/);
    evidence.assets.push({path: url.pathname, content_type: type});
  }
  evidence.checks.static_assets_and_mime = 'passed';
  const runResponse = await fetch(new URL('/api/2.0/mlflow/runs/get?run_id=' + reviewed.mlflow_evaluation_run_id, base));
  assert.ok(runResponse.ok);
  const {run} = await runResponse.json();
  assert.equal(run.info.status, 'FINISHED');
  assert.ok(run.data.metrics.some(metric => metric.key === 'test_reviewed/resnet18/lpips'));
  evidence.checks.finished_reviewed_run_and_metrics = 'passed';
  evidence.run_id = run.info.run_id;
  const registry = await fetch(new URL('/api/2.0/mlflow/registered-models/get?name=coco-colorizer-resnet18', base));
  assert.ok(registry.ok);
  const {registered_model: model} = await registry.json();
  assert.equal(model.name, 'coco-colorizer-resnet18');
  evidence.checks.registered_resnet18 = 'passed';
  evidence.registry_name = model.name;
  evidence.status = 'passed';
} catch (error) {
  evidence.status = 'failed'; evidence.error = error.stack; process.exitCode = 1;
}
fs.mkdirSync(path.join(root, 'docs/evidence'), {recursive: true});
fs.writeFileSync(path.join(root, 'docs/evidence/recette_mlflow_20261127.json'), JSON.stringify(evidence, null, 2));
console.log(JSON.stringify(evidence, null, 2));

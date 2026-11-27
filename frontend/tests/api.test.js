import test from 'node:test';
import assert from 'node:assert/strict';
import {health, predict, loadDemo} from '../src/services/api.js';

test('multipart inference carries latent alpha and exposes server/client latency', async () => {
  const original = globalThis.fetch;
  globalThis.fetch = async (url, request) => {
    assert.ok(url.endsWith('/predict/visualize'));
    assert.equal(request.method, 'POST');
    assert.equal(request.body.get('latent_alpha'), '0.5');
    assert.equal(request.body.get('file').name, 'photo.png');
    return new Response(new Blob(['png']), {headers: {'X-Inference-Latency-Ms': '12.3'}});
  };
  try {
    const result = await predict(new File(['image'], 'photo.png'), 0.5);
    assert.equal(result.serverMs, 12.3);
    assert.ok(result.clientMs >= 0);
    assert.equal(await result.image.text(), 'png');
  } finally {globalThis.fetch = original;}
});

test('missing latency stays unavailable; HTTP errors are surfaced', async () => {
  const original = globalThis.fetch;
  try {
    globalThis.fetch = async () => new Response('png');
    assert.equal((await predict(new File(['x'], 'x.png'))).serverMs, null);
    globalThis.fetch = async () => new Response(JSON.stringify({detail: 'Image invalide'}), {status: 400});
    await assert.rejects(predict(new File(['x'], 'x.png')), /Image invalide/);
    globalThis.fetch = async () => new Response('Unavailable', {status: 503});
    await assert.rejects(health(), /HTTP 503/);
    await assert.rejects(loadDemo(1), /Exemple indisponible/);
  } finally {globalThis.fetch = original;}
});

const API = import.meta.env?.VITE_API_URL || 'http://localhost:8000';

export async function health() {
  const response = await fetch(`${API}/health`);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

export async function predict(file, latentAlpha = null) {
  const form = new FormData();
  form.append('file', file);
  if (latentAlpha !== null) form.append('latent_alpha', String(latentAlpha));
  const started = performance.now();
  const response = await fetch(`${API}/predict/visualize`, {method: 'POST', body: form});
  if (!response.ok) {
    let detail;
    try { detail = (await response.json()).detail; } catch { /* Non-JSON upstream errors. */ }
    throw new Error(typeof detail === 'string' ? detail : `HTTP ${response.status}`);
  }
  const image = await response.blob();
  const clientMs = performance.now() - started;
  const header = response.headers.get('X-Inference-Latency-Ms');
  const serverMs = header === null ? null : Number(header);
  return {image, clientMs, serverMs: serverMs !== null && Number.isFinite(serverMs) && serverMs >= 0 ? serverMs : null};
}

export async function loadDemo(index) {
  const response = await fetch(`/examples/sample${index}.png`);
  if (!response.ok) throw new Error(`Exemple indisponible (HTTP ${response.status})`);
  return new File([await response.blob()], `sample${index}.png`, {type: 'image/png'});
}

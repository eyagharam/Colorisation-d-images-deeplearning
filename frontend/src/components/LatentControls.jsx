export default function LatentControls({enabled, alpha, busy, onEnabled, onAlpha}) {
  return <fieldset className="latentControls">
    <legend>Variantes de couleurs · expérimental</legend>
    <label><input type="checkbox" checked={enabled} onChange={event => onEnabled(event.target.checked)}/>
      Explorer les variantes apprises</label>
    {enabled && <>
      <label htmlFor="latent-alpha">Variante A — {Math.round(alpha * 100)} % — Variante B</label>
      <input id="latent-alpha" type="range" min="0" max="1" step="0.01" value={alpha}
        disabled={busy} onChange={event => onAlpha(Number(event.target.value))}/>
      <p className="muted">Ajustez puis cliquez sur Coloriser. Les variantes sont des propositions,
        sans garantie de couleurs historiques.</p>
    </>}
  </fieldset>;
}

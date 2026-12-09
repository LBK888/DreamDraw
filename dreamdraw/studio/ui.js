/* DreamDraw studio front end. nextSeed is also usable from Node (module.exports). */
function nextSeed(value) {
  if (/^-\d+$/.test(value)) return (BigInt(value) + 1n).toString();
  const match = /^(.*?)(\d+)$/.exec(value);
  if (!match) return value.slice(0, 126) + '-1';
  return match[1] + (BigInt(match[2]) + 1n).toString().padStart(match[2].length, '0');
}
const examples = ['a teddy bear', 'a penguin', 'a snowman', 'a robot', 'an elephant', 'a glass of red wine',
  'a burning house', 'a mountain landscape reflected in a lake'];
if (typeof module !== 'undefined') module.exports = { nextSeed, examples };
if (typeof document !== 'undefined') {
  const $ = id => document.getElementById(id);
  let result = null, health = null, busy = false;
  async function api(url, options) {
    const r = await fetch(url, options), data = await r.json();
    if (!r.ok) throw new Error(data.error || 'Request failed');
    return data;
  }
  function setBusy(value) {
    busy = value;
    for (const id of ['draw', 'random', 'prompt', 'seed', 'steps', 'detail', 'guidance']) $(id).disabled = value || !health;
    document.querySelectorAll('#presets button, #examples button').forEach(b => b.disabled = value);
  }
  function capture() {
    const steps = Number($('steps').value);
    if (!Number.isInteger(steps) || steps < health.minimum_steps || steps > health.maximum_steps)
      throw new Error('Steps must be a whole number from ' + health.minimum_steps + ' to ' + health.maximum_steps + '.');
    const prompt = $('prompt').value.trim(), seed = $('seed').value.trim();
    if (!prompt || !seed || seed.length > 128) throw new Error('Please enter a prompt and a seed (seed: up to 128 characters).');
    const request = { prompt, seed, steps, guidance: Number($('guidance').value) };
    if ($('detail').value !== '') request.level = Number($('detail').value);
    return request;
  }
  async function loadHealth() {
    setBusy(true);
    try {
      health = await api('/api/health');
      $('backend').textContent = [health.model, health.device.toUpperCase()].join(' · ');
      $('model-version').textContent = 'Model: ' + health.model + ' · weights ' + health.model_sha256.slice(0, 12) +
        ' · ' + health.candidates + ' candidates ranked by CLIP';
      $('presets').replaceChildren(...health.step_presets.map(value => {
        const b = document.createElement('button'); b.textContent = value + ' steps';
        b.onclick = () => { $('steps').value = value; }; return b;
      }));
      $('guidance').replaceChildren(...health.guidance_options.map(v => {
        const o = document.createElement('option'); o.value = String(v);
        o.textContent = String(v) + (v === health.default_guidance ? ' (default)' : ''); return o;
      }));
      $('guidance').value = String(health.default_guidance);
      $('steps').min = health.minimum_steps; $('steps').max = health.maximum_steps; $('steps').value = health.default_steps;
    } catch (e) { $('error').textContent = e.message; $('backend').textContent = 'Not connected'; }
    finally { setBusy(false); }
  }
  $('examples').replaceChildren(...examples.map(text => {
    const b = document.createElement('button'); b.textContent = text;
    b.onclick = () => { $('prompt').value = text; }; return b;
  }));
  loadHealth();
  $('random').onclick = () => { $('seed').value = crypto.getRandomValues(new Uint32Array(1))[0].toString(); };
  $('draw').onclick = async () => {
    if (busy) return;
    let request;
    try { request = capture(); } catch (e) { $('error').textContent = e.message; return; }
    setBusy(true); if (!$('fix-seed').checked) $('seed').value = nextSeed(request.seed);
    result = null; $('svg').disabled = $('json').disabled = true;
    const begin = performance.now(); $('error').textContent = ''; $('status').textContent = 'Drawing · seed ' + request.seed + ' …';
    try {
      result = await api('/api/generate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request) });
      $('drawing').innerHTML = result.svg;
      const seconds = (performance.now() - begin) / 1000, paths = result.drawing.paths.length;
      $('status').textContent = 'Native vector · seed ' + request.seed + ' · ' + request.steps + ' steps · ' + paths + ' paths · ' + seconds.toFixed(1) + ' s';
      $('svg').disabled = $('json').disabled = false;
    } catch (e) { $('error').textContent = e.message; $('status').textContent = 'Not finished · seed used: ' + request.seed; }
    finally { setBusy(false); }
  };
  function download(type) {
    if (!result) return;
    const a = document.createElement('a'); a.href = result.exports[type]; a.download = 'dreamdraw.' + type; a.click();
  }
  $('svg').onclick = () => download('svg'); $('json').onclick = () => download('json');
}

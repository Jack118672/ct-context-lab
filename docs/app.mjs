import {WINDOWS, SLICE_COUNT, STRESS_SEED, windowHU, phantomHU, contextInputs,
  demonstrationConfig} from './demo-math.mjs';

const $ = id => document.getElementById(id);
const sliceControl = $('slice-control');
const windowControl = $('window-control');
const downloadButton = $('download-config');
const copyConfigButton = $('copy-config');
let state = null;
let renderedWindow = null;
let version = 0;
const two = n => String(n + 1).padStart(2, '0');
const windowById = id => WINDOWS.find(w => w.id === id) || WINDOWS[0];

function drawPhantom(canvas, slice, window) {
  const ctx = canvas.getContext('2d');
  const size = canvas.width;
  const frame = ctx.createImageData(size, size);
  for (let py = 0; py < size; py += 1) {
    for (let px = 0; px < size; px += 1) {
      const x = ((px + .5) / size - .5) * 2;
      const y = ((py + .5) / size - .5) * 2;
      const gray = Math.round(windowHU(phantomHU(x, y, slice), window.level, window.width) * 255);
      const offset = (py * size + px) * 4;
      frame.data[offset] = gray;
      frame.data[offset + 1] = gray;
      frame.data[offset + 2] = gray;
      frame.data[offset + 3] = 255;
    }
  }
  ctx.putImageData(frame, 0, 0);
}

function renderChannelMap(id, slices, selectedWindow, statuses = []) {
  const root = $(id);
  root.replaceChildren();
  for (const [index, slice] of slices.entries()) {
    const group = document.createElement('div');
    group.className = 'channel-triplet';
    if (statuses[index] && statuses[index] !== 'available') group.classList.add('replaced');
    for (const [windowIndex, window] of WINDOWS.entries()) {
      const tile = document.createElement('div');
      tile.className = 'channel-tile';
      if (window.id === selectedWindow.id) tile.classList.add('selected-window');
      const canvas = document.createElement('canvas');
      canvas.width = 56; canvas.height = 56;
      canvas.setAttribute('role', 'img');
      canvas.setAttribute('aria-label', `Synthetic slice ${slice + 1}, level ${window.level}, width ${window.width}`);
      const label = document.createElement('span');
      label.textContent = String(windowIndex + 1);
      tile.append(canvas, label); group.append(tile);
      drawPhantom(canvas, slice, window);
    }
    const source = document.createElement('span');
    source.textContent = `Slice ${two(slice)}`;
    group.append(source); root.append(group);
  }
}

async function updateExplorer() {
  const token = ++version;
  state = null;
  renderedWindow = null;
  downloadButton.disabled = true;
  copyConfigButton.disabled = true;
  $('export-feedback').textContent = '';
  $('config-fallback').hidden = true;
  $('config-fallback').open = false;
  $('config-json').value = '';
  const center = Number(sliceControl.value);
  const probability = Number(document.querySelector('input[name="missing"]:checked').value);
  const selectedWindow = windowById(windowControl.value);
  $('slice-label').textContent = `${two(center)} / ${SLICE_COUNT}`;
  sliceControl.setAttribute('aria-valuetext', `Slice ${center + 1} of ${SLICE_COUNT}`);
  try {
    const nextState = await contextInputs(center, probability);
    if (token !== version) return;
    state = nextState;
    const inputs = [['previous', state.neighbors[0]], ['next', state.neighbors[1]]];
    for (const [side, neighbor] of inputs) {
      const reused = neighbor.reason !== 'available';
      $(`${side}-panel`).classList.toggle('replaced', reused);
      $(`${side}-index`).textContent = `Slice ${two(neighbor.selected)}`;
      $(`${side}-status`).textContent = neighbor.reason === 'boundary' ? 'Center reused · series boundary'
        : neighbor.reason === 'stress' ? 'Center reused · synthetic mask' : 'Adjacent slice available';
      const canvas = $(`${side}-canvas`);
      canvas.setAttribute('aria-label', `Synthetic ${side} input, source slice ${neighbor.selected + 1}, ${neighbor.reason === 'available' ? 'adjacent slice' : 'center replicated'}, ${selectedWindow.name}`);
      drawPhantom(canvas, neighbor.selected, selectedWindow);
    }
    $('center-index').textContent = `Slice ${two(center)}`;
    $('center-canvas').setAttribute('aria-label', `Synthetic center slice ${center + 1}, ${selectedWindow.name}`);
    drawPhantom($('center-canvas'), center, selectedWindow);
    const low = selectedWindow.level - selectedWindow.width / 2;
    const high = selectedWindow.level + selectedWindow.width / 2;
    $('window-range').textContent = `Displayed range: ${low} to ${high} HU`;
    $('replacement-count').textContent = `${state.finalReplacements} of 2 neighbors replaced`;
    $('replacement-breakdown').textContent = `${state.naturalReplacements} boundary fallback${state.naturalReplacements === 1 ? '' : 's'} · ${state.additionalReplacements} stress replacement${state.additionalReplacements === 1 ? '' : 's'}`;
    renderChannelMap('single-channels', state.single, selectedWindow);
    renderChannelMap('repeated-channels', state.repeated, selectedWindow);
    renderChannelMap('context-channels', state.context, selectedWindow, [state.neighbors[0].reason, 'available', state.neighbors[1].reason]);
    renderedWindow = selectedWindow;
    downloadButton.disabled = false;
    copyConfigButton.disabled = false;
  } catch (error) {
    if (token !== version) return;
    state = null;
    renderedWindow = null;
    downloadButton.disabled = true;
    copyConfigButton.disabled = true;
    $('replacement-count').textContent = 'The interactive explorer could not initialize.';
    $('replacement-breakdown').textContent = 'Use a current browser over HTTPS or localhost. Study methods remain readable below.';
    console.error(error);
  }
}

sliceControl.addEventListener('input', updateExplorer);
windowControl.addEventListener('change', updateExplorer);
document.querySelectorAll('input[name="missing"]').forEach(input => input.addEventListener('change', updateExplorer));

downloadButton.addEventListener('click', () => {
  if (!state || !renderedWindow || downloadButton.disabled) return;
  const config = demonstrationConfig(state, renderedWindow);
  const blob = new Blob([JSON.stringify(config, null, 2) + '\n'], {type: 'application/json'});
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `ct-context-phantom-slice-${two(state.center)}.json`;
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  $('export-feedback').textContent = 'JSON file prepared. If it does not appear, use Copy configuration.';
});

copyConfigButton.addEventListener('click', async () => {
  if (!state || !renderedWindow || copyConfigButton.disabled) return;
  const clickedVersion = version;
  const json = JSON.stringify(demonstrationConfig(state, renderedWindow), null, 2) + '\n';
  const fallback = $('config-fallback');
  const text = $('config-json');
  text.value = json;
  fallback.hidden = false;
  fallback.open = true;
  $('export-feedback').textContent = 'Preparing to copy configuration JSON. The exact rendered input configuration is available below.';
  try {
    await navigator.clipboard.writeText(json);
    if (clickedVersion !== version) return;
    fallback.hidden = true;
    $('export-feedback').textContent = 'Input configuration JSON copied to your clipboard.';
  } catch {
    if (clickedVersion !== version) return;
    $('export-feedback').textContent = 'Clipboard access is unavailable. The JSON below is selected; use your browser’s Copy command.';
    text.focus();
    text.select();
  }
});

document.querySelectorAll('[data-copy]').forEach(button => {
  button.addEventListener('click', async () => {
    const content = $(button.dataset.copy).textContent;
    try {
      await navigator.clipboard.writeText(content);
      const previous = button.textContent;
      button.textContent = 'Copied';
      $('copy-feedback').textContent = 'Command copied to your clipboard.';
      setTimeout(() => { button.textContent = previous; }, 1800);
    } catch {
      const range = document.createRange();
      range.selectNodeContents($(button.dataset.copy));
      const selection = window.getSelection();
      selection.removeAllRanges(); selection.addRange(range);
      $('copy-feedback').textContent = 'The command is selected. Use your browser’s Copy command.';
    }
  });
});

updateExplorer();

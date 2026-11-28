/** Exact input transformations for a synthetic educational phantom. No inference. */
export const WINDOWS = Object.freeze([
  Object.freeze({id: 'brain', name: 'Brain window', level: 40, width: 80}),
  Object.freeze({id: 'blood', name: 'Blood window', level: 80, width: 200}),
  Object.freeze({id: 'wide', name: 'Wide window', level: 40, width: 380}),
]);
export const STRESS_SEED = 3107;
export const SLICE_COUNT = 11;

export function windowHU(value, level, width) {
  if (![value, level, width].every(Number.isFinite) || width <= 0) {
    throw new RangeError('Window values must be finite and width must be positive.');
  }
  return Math.min(1, Math.max(0, (value - (level - width / 2)) / width));
}

export async function hashUniform(imageId, side, seed = STRESS_SEED) {
  if (!['previous', 'next'].includes(side)) throw new RangeError('Unknown neighbor side.');
  const bytes = new TextEncoder().encode(`${seed}|${imageId}|${side}`);
  const digest = new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256', bytes));
  let integer = 0n;
  for (let i = 0; i < 8; i += 1) integer = (integer << 8n) | BigInt(digest[i]);
  // Same first-eight-byte integer and divisor as ct_pipeline.py.
  return Number(integer) / 2 ** 64;
}

export async function missingNeighbor(imageId, side, probability, seed = STRESS_SEED) {
  if (!Number.isFinite(probability) || probability < 0 || probability > 1) {
    throw new RangeError('Missing-neighbor probability must be between 0 and 1.');
  }
  return (await hashUniform(imageId, side, seed)) < probability;
}

export async function contextInputs(center, probability = 0, total = SLICE_COUNT, seed = STRESS_SEED) {
  if (!Number.isInteger(center) || !Number.isInteger(total) || total < 1 || center < 0 || center >= total) {
    throw new RangeError('Center slice must be inside this series.');
  }
  const imageId = `phantom_${String(center).padStart(2, '0')}`;
  const neighbors = await Promise.all(['previous', 'next'].map(async (side, i) => {
    const availableIndex = center + (i === 0 ? -1 : 1);
    const boundary = availableIndex < 0 || availableIndex >= total;
    const masked = await missingNeighbor(imageId, side, probability, seed);
    const reason = boundary ? 'boundary' : masked ? 'stress' : 'available';
    return {side, original: boundary ? center : availableIndex,
      selected: boundary || masked ? center : availableIndex, reason};
  }));
  const natural = neighbors.filter(x => x.reason === 'boundary').length;
  const additional = neighbors.filter(x => x.reason === 'stress').length;
  return {center, imageId, total, probability, seed, neighbors,
    single: [center], repeated: [center, center, center],
    context: [neighbors[0].selected, center, neighbors[1].selected],
    naturalReplacements: natural, additionalReplacements: additional,
    finalReplacements: natural + additional, fallbackRate: (natural + additional) / 2};
}

export function channelMap(indices) {
  return indices.flatMap((slice, triplet) => WINDOWS.map(window => ({
    slice, triplet, window: window.id, level: window.level, width: window.width,
  })));
}

/** Analytic shapes with invented HU-like values. This is not patient anatomy. */
export function phantomHU(x, y, slice, total = SLICE_COUNT) {
  const z = total === 1 ? 0 : (slice / (total - 1) - 0.5) * 2;
  const scale = 0.80 + 0.17 * Math.cos(z * Math.PI / 2);
  const radius = (x / (0.73 * scale)) ** 2 + (y / (0.88 * scale)) ** 2;
  if (radius > 1.04) return -1000;
  if (radius > 0.95) return 45;
  if (radius > 0.82) return 650 + 70 * Math.sin(y * 11 + z);
  let value = 33 + 3 * Math.sin(x * 22 + z * 2) * Math.cos(y * 19 - z);
  if (Math.abs(x) < 0.012 && y < 0.48) value = 10;
  const ventricularLeft = ((x + .105) / .082) ** 2 + ((y + .015) / .18) ** 2;
  const ventricularRight = ((x - .105) / .082) ** 2 + ((y + .015) / .18) ** 2;
  if (Math.min(ventricularLeft, ventricularRight) < 1) value = 9;
  // A known artificial bright feature varies smoothly across slices.
  value += 68 * Math.exp(-((x - .28) ** 2 / .008 + (y + .24) ** 2 / .014 + z ** 2 / .12));
  return value;
}

export function demonstrationConfig(state, window) {
  return {
    title: 'CT Context Lab synthetic input demonstration',
    containsPatientData: false, performsModelInference: false,
    pipelineCompatibility: 'HU window equation and SHA-256 masking convention match ct_pipeline.py',
    phantom: {sliceCount: state.total, centerIndexZeroBased: state.center,
      illustrativeSpacingMm: 5, note: 'Procedural phantom; spacing is illustrative, not read from DICOM.'},
    selectedPreviewWindow: window, allInputWindows: WINDOWS,
    missingNeighborProbability: state.probability, stressSeed: state.seed,
    neighbors: state.neighbors,
    inputs: {single: channelMap(state.single), repeated: channelMap(state.repeated), context: channelMap(state.context)},
    fallback: {natural: state.naturalReplacements, additional: state.additionalReplacements,
      final: state.finalReplacements, possible: 2, rate: state.fallbackRate},
    researchRepository: 'https://github.com/Jack118672/ct-context-lab',
  };
}

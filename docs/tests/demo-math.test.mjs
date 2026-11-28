import test from 'node:test';
import assert from 'node:assert/strict';
import {WINDOWS, windowHU, hashUniform, missingNeighbor, contextInputs, channelMap,
  phantomHU, demonstrationConfig} from '../demo-math.mjs';

test('windowing has correct endpoints, center and clipping', () => {
  assert.equal(windowHU(0, 40, 80), 0);
  assert.equal(windowHU(40, 40, 80), .5);
  assert.equal(windowHU(80, 40, 80), 1);
  assert.equal(windowHU(-1000, 40, 80), 0);
  assert.equal(windowHU(700, 40, 80), 1);
  assert.equal(windowHU(-20, 80, 200), 0);
  assert.equal(windowHU(180, 80, 200), 1);
  assert.equal(windowHU(-150, 40, 380), 0);
  assert.equal(windowHU(230, 40, 380), 1);
});

test('invalid numeric window parameters fail explicitly', () => {
  assert.throws(() => windowHU(1, 0, 0), RangeError);
  assert.throws(() => windowHU(NaN, 40, 80), RangeError);
  assert.throws(() => windowHU(1, Infinity, 80), RangeError);
});

test('SHA masking matches independently calculated Python fixtures', async () => {
  const fixtures = [[0, 'previous', .21222161582417934], [0, 'next', .9997680178419189],
    [5, 'previous', .9929557700720496], [5, 'next', .5273400389438734],
    [10, 'previous', .848206096179443], [10, 'next', .1690394741630564]];
  for (const [slice, side, expected] of fixtures) {
    assert.equal(await hashUniform(`phantom_${String(slice).padStart(2, '0')}`, side, 3107), expected);
  }
});

test('missingness is deterministic and nested across stress levels', async () => {
  for (let i = 0; i < 11; i += 1) {
    for (const side of ['previous', 'next']) {
      const id = `phantom_${String(i).padStart(2, '0')}`;
      const masks = await Promise.all([0, .25, .5, 1].map(p => missingNeighbor(id, side, p)));
      assert.equal(masks[0], false);
      assert.equal(masks[3], true);
      assert.ok(!masks[1] || masks[2]);
      assert.equal(masks[2], await missingNeighbor(id, side, .5));
    }
  }
});

test('unmasked interior context uses adjacent slices', async () => {
  const state = await contextInputs(5, 0);
  assert.deepEqual(state.single, [5]);
  assert.deepEqual(state.repeated, [5, 5, 5]);
  assert.deepEqual(state.context, [4, 5, 6]);
  assert.equal(state.finalReplacements, 0);
});

test('first and last slice naturally replicate only the unavailable neighbor', async () => {
  const first = await contextInputs(0, 0);
  const last = await contextInputs(10, 0);
  assert.deepEqual(first.context, [0, 0, 1]);
  assert.deepEqual(last.context, [9, 10, 10]);
  assert.equal(first.naturalReplacements, 1);
  assert.equal(last.naturalReplacements, 1);
  assert.equal(first.additionalReplacements, 0);
  assert.equal(last.fallbackRate, .5);
});

test('full stress counts only originally valid extra replacements', async () => {
  const boundary = await contextInputs(0, 1);
  const interior = await contextInputs(5, 1);
  assert.deepEqual(boundary.context, [0, 0, 0]);
  assert.equal(boundary.naturalReplacements, 1);
  assert.equal(boundary.additionalReplacements, 1);
  assert.equal(boundary.finalReplacements, 2);
  assert.equal(interior.naturalReplacements, 0);
  assert.equal(interior.additionalReplacements, 2);
  assert.equal(interior.fallbackRate, 1);
});

test('invalid index, probability and neighbor arguments reject', async () => {
  await assert.rejects(() => contextInputs(-1), RangeError);
  await assert.rejects(() => contextInputs(11), RangeError);
  await assert.rejects(() => contextInputs(1.5), RangeError);
  await assert.rejects(() => contextInputs(2, 1.1), RangeError);
  await assert.rejects(() => missingNeighbor('case', 'next', -.1), RangeError);
  await assert.rejects(() => hashUniform('case', 'left'), RangeError);
});

test('tensor channels are in slice-major then window order', () => {
  const single = channelMap([5]);
  const context = channelMap([4, 5, 6]);
  assert.equal(single.length, 3);
  assert.equal(context.length, 9);
  assert.deepEqual(context.map(x => x.slice), [4, 4, 4, 5, 5, 5, 6, 6, 6]);
  assert.deepEqual(single.map(x => [x.level, x.width]), [[40, 80], [80, 200], [40, 380]]);
});

test('procedural phantom is deterministic, finite and varies between planes', () => {
  assert.equal(phantomHU(.28, -.24, 5), phantomHU(.28, -.24, 5));
  assert.equal(phantomHU(1, 1, 5), -1000);
  assert.notEqual(phantomHU(.28, -.24, 5), phantomHU(.28, -.24, 0));
  for (let slice = 0; slice < 11; slice += 1) {
    for (let y = -1; y <= 1; y += .2) for (let x = -1; x <= 1; x += .2) {
      assert.ok(Number.isFinite(phantomHU(x, y, slice)));
    }
  }
});

test('download configuration preserves exact state and research-only provenance', async () => {
  const state = await contextInputs(5, .5);
  const config = demonstrationConfig(state, WINDOWS[1]);
  assert.equal(config.containsPatientData, false);
  assert.equal(config.performsModelInference, false);
  assert.equal(config.selectedPreviewWindow.width, 200);
  assert.equal(config.inputs.context.length, 9);
  assert.equal(config.stressSeed, 3107);
  assert.deepEqual(JSON.parse(JSON.stringify(config)), config);
});

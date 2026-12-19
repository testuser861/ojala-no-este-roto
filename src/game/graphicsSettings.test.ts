import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeEffectiveBudgets,
  getDefaultGraphicsSettings,
  getPresetSettings,
  getTaaJitterPixels,
  halton,
  sanitizeGraphicsSettings,
  shouldUsePostProcessPipeline,
  VALID_RESOLUTION_SCALES,
} from './graphicsSettings';

test('Halton TAA jitter produces 8 distinct bounded sub-pixel offsets within [-0.5, 0.5]', () => {
  assert.ok(halton(1, 2) > 0 && halton(1, 2) < 1);
  const seen = new Set<string>();
  for (let f = 0; f < 8; f++) {
    const j = getTaaJitterPixels(f);
    assert.ok(j.x >= -0.5 && j.x <= 0.5, `jitter x out of bounds: ${j.x}`);
    assert.ok(j.y >= -0.5 && j.y <= 0.5, `jitter y out of bounds: ${j.y}`);
    seen.add(`${j.x.toFixed(4)},${j.y.toFixed(4)}`);
  }
  assert.equal(seen.size, 8);
  assert.deepEqual(getTaaJitterPixels(0), getTaaJitterPixels(8));
});

test('Post-process pipeline activates for TAA, FXAA, FSR, or CAS and bypasses when all off', () => {
  const base = getPresetSettings('high');
  assert.equal(shouldUsePostProcessPipeline(base), true);
  assert.equal(
    shouldUsePostProcessPipeline({ ...base, antiAliasing: 'off', upscaler: 'off' }),
    false
  );
  assert.equal(
    shouldUsePostProcessPipeline({ ...base, antiAliasing: 'taa', upscaler: 'off' }),
    true
  );
  assert.equal(
    shouldUsePostProcessPipeline({ ...base, antiAliasing: 'off', upscaler: 'fsr' }),
    true
  );
});

test('Graphics presets configure real resolution scales, TAA/FSR, anisotropy, and budgets cleanly', () => {
  const low = getPresetSettings('low');
  const med = getPresetSettings('medium');
  const high = getPresetSettings('high');
  const ultra = getPresetSettings('ultra');

  assert.equal(low.upscaler, 'fsr');
  assert.ok(low.resolutionScale < 0.8);
  assert.equal(computeEffectiveBudgets(low).rainMaxCount, 0);
  assert.equal(computeEffectiveBudgets(low).shadowMapSize, 0);
  assert.equal(computeEffectiveBudgets(low).maxStreetLights, 0);

  assert.equal(med.upscaler, 'fsr');
  assert.equal(high.antiAliasing, 'taa');
  assert.equal(ultra.antiAliasing, 'taa');
  assert.equal(ultra.anisotropy, 16);
  assert.equal(computeEffectiveBudgets(ultra).shadowMapSize, 2048);
  assert.ok(computeEffectiveBudgets(ultra).rainMaxCount > 0);
  assert.ok(computeEffectiveBudgets(ultra).pedTarget > computeEffectiveBudgets(low).pedTarget);
  assert.ok(computeEffectiveBudgets(ultra).npcVehicleTarget > computeEffectiveBudgets(low).npcVehicleTarget);
});

test('sanitizeGraphicsSettings clamps invalid values and snaps to valid resolution scales', () => {
  const fallback = getDefaultGraphicsSettings(false);
  const out = sanitizeGraphicsSettings(
    {
      resolutionScale: 0.67,
      antiAliasing: 'taa',
      upscaler: 'fsr',
      sharpness: 93,
      anisotropy: 16,
      viewDistanceM: 9999,
      shadows: 'high',
    },
    fallback
  );
  assert.ok(VALID_RESOLUTION_SCALES.includes(out.resolutionScale as (typeof VALID_RESOLUTION_SCALES)[number]));
  assert.equal(out.resolutionScale, 0.65);
  assert.equal(out.antiAliasing, 'taa');
  assert.equal(out.upscaler, 'fsr');
  assert.equal(out.sharpness, 95);
  assert.equal(out.anisotropy, 16);
  assert.equal(out.viewDistanceM, 950);
  assert.equal(out.shadows, 'high');
});

'use strict';
/**
 * The JavaScript half of the test suite.
 *
 * It asserts against the SAME `tests/vectors.json` the Python suite uses. That
 * symmetry is the point: the contract is a data file, and both implementations
 * are measured against it rather than against each other's current behaviour.
 * `tests/test_parity.py` then closes the loop by fuzzing both at once.
 *
 * Run: npm test
 */

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const h = require('../../js/holdout.js');

const VECTORS = JSON.parse(
  fs.readFileSync(path.join(__dirname, '..', 'vectors.json'), 'utf8'),
);

// --------------------------------------------------------------------------
// The contract, as data
// --------------------------------------------------------------------------

test('normalizeKey matches the contract vectors', () => {
  for (const [raw, expected] of VECTORS.normalize) {
    assert.equal(h.normalizeKey(raw), expected, `normalizeKey(${JSON.stringify(raw)})`);
  }
});

test('bucketOf matches the contract vectors', () => {
  for (const [key, expected] of VECTORS.bucket) {
    assert.equal(h.bucketOf(key), expected, `bucketOf(${JSON.stringify(key)})`);
  }
});

test('isHoldout matches the contract vectors', () => {
  for (const [key, pct, expected] of VECTORS.is_holdout) {
    assert.equal(h.isHoldout(key, pct), expected, `isHoldout(${JSON.stringify(key)}, ${pct})`);
  }
});

// --------------------------------------------------------------------------
// The properties, asserted independently of Python
// --------------------------------------------------------------------------

const KEYS = Array.from({ length: 5000 }, (_, i) => `entity-${String(i).padStart(5, '0')}`);

test('assignment is stable across calls', () => {
  assert.deepEqual(KEYS.map((k) => h.isHoldout(k, 20)), KEYS.map((k) => h.isHoldout(k, 20)));
});

test('assignment is independent of insertion order', () => {
  const before = new Map(KEYS.slice(0, 1000).map((k) => [k, h.isHoldout(k, 20)]));
  // Growing the population must not move anyone already assigned.
  for (const [key, wasHoldout] of before) {
    assert.equal(h.isHoldout(key, 20), wasHoldout, key);
  }
});

test('widening the holdout only ever adds', () => {
  for (const [low, high] of [[5, 20], [20, 30], [20, 50], [33, 50]]) {
    const held = new Set(KEYS.filter((k) => h.isHoldout(k, low)));
    const wider = new Set(KEYS.filter((k) => h.isHoldout(k, high)));
    for (const key of held) {
      assert.ok(wider.has(key), `widening ${low}% -> ${high}% released ${key}`);
    }
  }
});

test('realised rate is close to the target', () => {
  for (const pct of [5, 20, 33, 50]) {
    const realised = (100 * KEYS.filter((k) => h.isHoldout(k, pct)).length) / KEYS.length;
    assert.ok(Math.abs(realised - pct) < 2.0, `target ${pct}%, realised ${realised.toFixed(2)}%`);
  }
});

test('equivalent spellings land together', () => {
  for (const [a, b] of [['AB-1201', '  ab-1201  '], ['ab 1201', 'AB   1201'], ['Site/42', 'site/42\n']]) {
    assert.equal(h.normalizeKey(a), h.normalizeKey(b));
    assert.equal(h.isHoldout(a, 20), h.isHoldout(b, 20));
  }
});

test('punctuation is not silently stripped', () => {
  // 'AB-1201' and 'AB1201' may be genuinely different entities. Guessing is worse.
  assert.notEqual(h.normalizeKey('AB-1201'), h.normalizeKey('AB1201'));
});

// --------------------------------------------------------------------------
// Validation, which must throw rather than silently correct
// --------------------------------------------------------------------------

test('out-of-range pct throws instead of clamping', () => {
  // Silent clamping is how a test set quietly shrinks: an unset env var
  // becomes 0, the code "helpfully" substitutes a default, and nobody learns
  // the configuration was wrong.
  assert.throws(() => h.isHoldout('x', 0), RangeError);
  assert.throws(() => h.isHoldout('x', 4), RangeError);
  assert.throws(() => h.isHoldout('x', 51), RangeError);
  assert.throws(() => h.isHoldout('x', 100), RangeError);
});

test('non-integer pct throws', () => {
  assert.throws(() => h.isHoldout('x', 20.5), TypeError);
  assert.throws(() => h.isHoldout('x', '20'), TypeError);
});

test('null and undefined keys normalise to the empty string', () => {
  assert.equal(h.normalizeKey(null), '');
  assert.equal(h.normalizeKey(undefined), '');
});

// --------------------------------------------------------------------------
// split()
// --------------------------------------------------------------------------

test('split partitions without loss or overlap', () => {
  const { train, holdout } = h.split(KEYS, 20);
  const overlap = train.filter((k) => new Set(holdout).has(k));

  assert.equal(overlap.length, 0, 'train and holdout must be disjoint');
  assert.equal(train.length + holdout.length, KEYS.length);
  assert.ok(holdout.length > 0 && train.length > 0);
});

test('split de-duplicates and sorts', () => {
  const { train, holdout } = h.split(['B-2', 'b-2', '  B-2  ', 'A-1'], 20);
  const all = [...train, ...holdout];
  assert.equal(new Set(all).size, all.length, 'no duplicates after normalisation');
  assert.deepEqual([...train].sort(), train, 'train is sorted');
  assert.deepEqual([...holdout].sort(), holdout, 'holdout is sorted');
});

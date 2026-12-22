'use strict';
/**
 * holdout-contract — the JavaScript half of the contract.
 *
 * This file must agree with `src/holdout_contract/contract.py` on every input,
 * bit for bit. That is not a convention maintained by discipline: the Python
 * test suite shells out to `node` and fuzzes several thousand keys through both
 * implementations, and CI fails if they ever disagree (`tests/test_parity.py`).
 *
 * Why two implementations at all? Because the split has to be enforced in both
 * places it can be violated. Training happens in Python; serving, labelling and
 * data collection happen in the application. If only the training side knows
 * what the test set is, the application will cheerfully hand it a test record
 * to learn from, and nothing will ever report an error.
 *
 * Keep this file dependency-free. It is small on purpose so that porting it to
 * a third language stays a half-hour job.
 */

const crypto = require('node:crypto');

const PCT_DEFAULT = 20;
const PCT_MIN = 5;
const PCT_MAX = 50;

/**
 * Canonicalise an entity identifier before hashing.
 *
 * Must match `normalize_key` in Python exactly: strip, collapse internal
 * whitespace runs to one space, lowercase.
 *
 * Note: Python uses `str.casefold()` and this uses `toLowerCase()`. They differ
 * on a handful of exotic characters (German ß, Cherokee). Entity identifiers in
 * practice are ASCII alphanumerics with separators, and the parity fuzz test
 * covers that alphabet. If your keys can contain arbitrary Unicode, test that
 * case explicitly before trusting the contract.
 *
 * @param {unknown} key
 * @returns {string}
 */
function normalizeKey(key) {
  if (key === null || key === undefined) return '';
  return String(key).trim().replace(/\s+/g, ' ').toLowerCase();
}

/**
 * Map a key to a stable bucket in [0, 100).
 *
 * SHA-1 is a portable fixed hash here, not a security primitive. A
 * language-native hash would not survive the trip between runtimes, which is
 * the entire problem this module solves.
 *
 * @param {unknown} key
 * @returns {number}
 */
function bucketOf(key) {
  const digest = crypto.createHash('sha1').update(normalizeKey(key), 'utf8').digest('hex');
  return parseInt(digest.slice(0, 8), 16) % 100;
}

/**
 * Validate a holdout percentage, throwing rather than silently clamping.
 *
 * Silent clamping is how a test set quietly shrinks: someone passes 0 from an
 * unset environment variable, the code "helpfully" substitutes the default, and
 * nobody learns that the configuration was wrong.
 *
 * @param {number} pct
 * @returns {number}
 */
function validatePct(pct) {
  if (typeof pct !== 'number' || !Number.isInteger(pct)) {
    throw new TypeError(`pct must be an integer, got ${typeof pct}`);
  }
  if (pct < PCT_MIN || pct > PCT_MAX) {
    throw new RangeError(
      `pct must be between ${PCT_MIN} and ${PCT_MAX} (got ${pct}). ` +
        'Below the floor the holdout is too small to say anything; above the ' +
        'ceiling you are no longer training on most of your data.',
    );
  }
  return pct;
}

/**
 * True if this entity belongs to the permanent holdout set.
 *
 * @param {unknown} key    Entity identifier (not a row identifier).
 * @param {number} [pct]   Holdout percentage.
 * @returns {boolean}
 */
function isHoldout(key, pct = PCT_DEFAULT) {
  return bucketOf(key) < validatePct(pct);
}

/**
 * Partition keys into `{ train, holdout }`, normalised, de-duplicated, sorted.
 *
 * @param {Iterable<unknown>} keys
 * @param {number} [pct]
 * @returns {{ train: string[], holdout: string[] }}
 */
function split(keys, pct = PCT_DEFAULT) {
  validatePct(pct);
  const train = new Set();
  const holdout = new Set();
  for (const key of keys) {
    (isHoldout(key, pct) ? holdout : train).add(normalizeKey(key));
  }
  return {
    train: [...train].sort(),
    holdout: [...holdout].sort(),
  };
}

module.exports = {
  PCT_DEFAULT,
  PCT_MIN,
  PCT_MAX,
  normalizeKey,
  bucketOf,
  isHoldout,
  split,
};

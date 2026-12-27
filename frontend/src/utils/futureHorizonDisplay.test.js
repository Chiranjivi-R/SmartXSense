import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  formatFutureModelStatus,
  getFutureHistoricalWindow,
  sliceFutureHistoricalTail,
} from './futureHorizonDisplay.js';

describe('Phase 3 Future Horizon display helpers', () => {
  const makeHistory = (n) => Array.from({ length: n }, (_, i) => ({
    timestamp: `2025-01-${String(i + 1).padStart(2, '0')}`,
    actual: 100 + i,
  }));

  it('applies exact adaptive historical observation window rules', () => {
    assert.equal(getFutureHistoricalWindow(7), 7);
    assert.equal(getFutureHistoricalWindow(14), 7);
    assert.equal(getFutureHistoricalWindow(24), 14);
    assert.equal(getFutureHistoricalWindow(30), 14);
    assert.equal(getFutureHistoricalWindow(48), 30);
    assert.equal(getFutureHistoricalWindow(168), 30);
  });

  it('slices trailing observations chronologically for each tested horizon', () => {
    const history = makeHistory(40);
    for (const [horizon, expectedLen] of [[7, 7], [14, 7], [24, 14], [30, 14], [48, 30]]) {
      const sliced = sliceFutureHistoricalTail(history, horizon);
      assert.equal(sliced.length, expectedLen);
      assert.equal(sliced[sliced.length - 1].actual, 139);
      assert.equal(sliced[0].actual, 140 - expectedLen);
    }
  });

  it('handles short historical datasets cleanly without padding or fabricating rows', () => {
    const shortHistory = makeHistory(5);
    const sliced = sliceFutureHistoricalTail(shortHistory, 48);
    assert.equal(sliced.length, 5);
    assert.equal(sliced[0].actual, 100);
    assert.equal(sliced[4].actual, 104);
  });

  it('formats selected model artifact status clearly', () => {
    assert.equal(formatFutureModelStatus('xgboost', { source: 'reused_artifact' }), 'XGBoost – Loaded');
    assert.equal(formatFutureModelStatus('random_forest', { source: 'trained_in_session' }), 'Random Forest – Trained');
    assert.equal(formatFutureModelStatus('xgboost', null), null);
  });
});

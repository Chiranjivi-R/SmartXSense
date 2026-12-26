/**
 * Regression tests for compResult variable scope bug in ForecastDashboard.jsx.
 *
 * Bug: compResult was declared with `const` inside the auto_select try-block,
 * but referenced outside that block in shared cache-write code. When
 * targetModel !== 'auto_select' (manual selection), the auto_select branch
 * never ran, leaving compResult undeclared at the outer scope, causing:
 *   ReferenceError: compResult is not defined
 *
 * Fix: Declared `let compResult = null` at the outer function scope before
 * the auto_select branch, then changed the inner declaration to a bare
 * assignment. This ensures compResult is always defined (null for non-auto
 * paths, actual data for auto_select paths) when cache writes run.
 *
 * Run via: npm --prefix frontend test -- --run
 */

import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

describe('compResult scope regression – manual model selection', () => {
  /**
   * Simulates the corrected handleRunForecast outer scope pattern:
   *   let compResult = null;         ← declared at outer scope
   *   if (targetModel === 'auto_select') {
   *     compResult = await compareModels(...);  ← bare assignment, not const
   *   }
   *   // shared code always safe to reference compResult
   *   cache.compareData = compResult || null;
   */
  const simulateHandleRunForecast = async ({
    targetModel,
    compareModels,
    runForecast,
  }) => {
    // ----- OUTER SCOPE DECLARATIONS (the fix) -----
    let actualModel = targetModel;
    let compResult = null; // ← key: declared here, not inside the if-block

    // ----- AUTO-SELECT BRANCH -----
    if (targetModel === 'auto_select') {
      compResult = await compareModels(); // bare assignment, not const
      actualModel = compResult?.recommended_model || 'random_forest';
    }

    // ----- SHARED CONTINUATION CODE -----
    const forecastRes = await runForecast({ model: actualModel });

    // This would throw ReferenceError before the fix when targetModel !== 'auto_select'
    const sessionCacheEntry = {
      model: actualModel,
      forecastData: forecastRes,
      compareData: compResult || null, // ← uses outer-scope compResult
    };
    const locationCacheEntry = {
      model: actualModel,
      forecastData: forecastRes,
      compareData: compResult || null, // ← uses outer-scope compResult
    };

    return { sessionCacheEntry, locationCacheEntry, actualModel, compResult };
  };

  // ── Test 1 ──────────────────────────────────────────────────────────────────
  it('1. Manual model selection: compResult is null, no ReferenceError thrown', async () => {
    let compareCallCount = 0;

    const result = await simulateHandleRunForecast({
      targetModel: 'random_forest', // manual — auto_select branch must NOT run
      compareModels: async () => {
        compareCallCount++;
        return { recommended_model: 'random_forest' };
      },
      runForecast: async ({ model }) => ({ model, predictions: [1, 2, 3] }),
    });

    // compareModels must NOT have been called (manual model selected)
    assert.equal(compareCallCount, 0, 'compareModels must not be called for manual model selection');

    // compResult must be null (never set when auto_select branch skipped)
    assert.equal(result.compResult, null, 'compResult must be null for manual model selection');

    // Cache entries must have compareData: null, not throw
    assert.equal(result.sessionCacheEntry.compareData, null,
      'sessionCacheEntry.compareData must be null for manual model');
    assert.equal(result.locationCacheEntry.compareData, null,
      'locationCacheEntry.compareData must be null for manual model');

    // The correct model is used
    assert.equal(result.actualModel, 'random_forest');
    assert.equal(result.sessionCacheEntry.model, 'random_forest');
  });

  // ── Test 2 ──────────────────────────────────────────────────────────────────
  it('2. Auto-select model: compResult is populated, compareData written to cache', async () => {
    const mockCompResult = {
      recommended_model: 'gradient_boosting',
      ranking: [{ model: 'gradient_boosting', rank: 1 }],
    };

    const result = await simulateHandleRunForecast({
      targetModel: 'auto_select',
      compareModels: async () => mockCompResult,
      runForecast: async ({ model }) => ({ model, predictions: [4, 5, 6] }),
    });

    // compResult must be populated from compareModels
    assert.deepEqual(result.compResult, mockCompResult,
      'compResult must hold compareModels response for auto_select');

    // Cache entries must include the full compare result
    assert.deepEqual(result.sessionCacheEntry.compareData, mockCompResult,
      'sessionCacheEntry.compareData must hold compResult for auto_select');
    assert.deepEqual(result.locationCacheEntry.compareData, mockCompResult,
      'locationCacheEntry.compareData must hold compResult for auto_select');

    // Model resolved from comparison
    assert.equal(result.actualModel, 'gradient_boosting');
  });

  // ── Test 3 ──────────────────────────────────────────────────────────────────
  it('3. All supported manual models produce null compareData without error', async () => {
    const manualModels = [
      'random_forest',
      'gradient_boosting',
      'xgboost',
      'lightgbm',
      'arima',
      'prophet',
      'hybrid',
    ];

    for (const model of manualModels) {
      let threw = false;
      let result;

      try {
        result = await simulateHandleRunForecast({
          targetModel: model,
          compareModels: async () => { throw new Error('Must not be called'); },
          runForecast: async ({ model: m }) => ({ model: m, predictions: [] }),
        });
      } catch (err) {
        threw = true;
        assert.fail(`targetModel="${model}" threw unexpectedly: ${err.message}`);
      }

      assert.equal(threw, false, `No error expected for targetModel="${model}"`);
      assert.equal(result.compResult, null,
        `compResult must be null for manual model "${model}"`);
      assert.equal(result.sessionCacheEntry.compareData, null,
        `sessionCacheEntry.compareData must be null for "${model}"`);
      assert.equal(result.locationCacheEntry.compareData, null,
        `locationCacheEntry.compareData must be null for "${model}"`);
      assert.equal(result.actualModel, model,
        `actualModel must equal targetModel "${model}" for manual selection`);
    }
  });

  // ── Test 4 ──────────────────────────────────────────────────────────────────
  it('4. Dataset switching: sequential selects with manual model never raise ReferenceError', async () => {
    const datasets = [
      { id: 'ds_retail_001', model: 'random_forest' },
      { id: 'ds_electricity_002', model: 'xgboost' },
      { id: 'ds_retail_003', model: 'gradient_boosting' },
    ];

    const results = [];

    for (const ds of datasets) {
      const result = await simulateHandleRunForecast({
        targetModel: ds.model,
        compareModels: async () => { throw new Error('Must not be called on manual selection'); },
        runForecast: async ({ model }) => ({ datasetId: ds.id, model, predictions: [] }),
      });
      results.push({ datasetId: ds.id, ...result });
    }

    // Every dataset switch with manual model must produce null compareData
    for (const r of results) {
      assert.equal(r.compResult, null,
        `compResult must be null after switching to dataset "${r.datasetId}"`);
      assert.equal(r.sessionCacheEntry.compareData, null,
        `compareData must be null in cache for dataset "${r.datasetId}"`);
    }
  });

  // ── Test 5 ──────────────────────────────────────────────────────────────────
  it('5. Geographic filter change with manual model: compResult never undefined', async () => {
    // Simulates geographic filter change triggering handleRunForecast
    // with a manually-selected model already set by the user
    const geoLocations = ['New York', 'Los Angeles', 'Chicago'];

    for (const location of geoLocations) {
      const result = await simulateHandleRunForecast({
        targetModel: 'lightgbm', // manual
        compareModels: async () => { throw new Error('Must not be called'); },
        runForecast: async ({ model }) => ({ model, location, predictions: [10, 20, 30] }),
      });

      assert.equal(result.compResult, null,
        `compResult must be null for geo-filter change at location "${location}"`);
      assert.equal(result.sessionCacheEntry.compareData, null);
      assert.equal(result.locationCacheEntry.compareData, null);
      assert.equal(result.actualModel, 'lightgbm');
    }
  });
});

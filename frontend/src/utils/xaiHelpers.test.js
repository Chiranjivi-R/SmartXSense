import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  aggregateByFeatureGroup,
  classifyFeatureGroup,
  compareShapAndLime,
  extractFeatureNameFromRule,
  isLimeSupportedModel,
  isPiiOrIdentifier,
  normalizeAttributionRows,
} from './xaiHelpers.js';

describe('Phase 2B xaiHelpers utilities', () => {
  it('checks LIME model compatibility accurately', () => {
    assert.equal(isLimeSupportedModel('random_forest'), true);
    assert.equal(isLimeSupportedModel('xgboost'), true);
    assert.equal(isLimeSupportedModel('trend_xgboost'), true);
    assert.equal(isLimeSupportedModel('hybrid'), false);
    assert.equal(isLimeSupportedModel('lstm'), false);
    assert.equal(isLimeSupportedModel('cnn_lstm'), false);
  });

  it('extracts base feature names from LIME rule strings and blocks PII/identifiers', () => {
    assert.equal(extractFeatureNameFromRule('10.00 < lag_7 <= 20.00'), 'lag_7');
    assert.equal(extractFeatureNameFromRule('temperature > 25.4'), 'temperature');
    assert.equal(isPiiOrIdentifier('customer_id <= 123.0'), true);
    assert.equal(isPiiOrIdentifier('10.0 < Customer Name <= 20.0'), true);
    assert.equal(isPiiOrIdentifier('order_id'), true);
    assert.equal(isPiiOrIdentifier('lag_7 <= 50.0'), false);
  });

  it('classifies features deterministically using Phase B/C semantic mappings and fallback rules', () => {
    const semantic = {
      temp_c: { role: 'weather', semantic_family: 'weather' },
      my_custom_zone: { role: 'geographic', semantic_family: 'geography' },
      custom_event: { role: 'calendar', semantic_family: 'calendar' },
    };
    assert.equal(classifyFeatureGroup('lag_24', semantic), 'Historical Demand');
    assert.equal(classifyFeatureGroup('rolling_mean_7', semantic), 'Historical Demand');
    assert.equal(classifyFeatureGroup('temp_c', semantic), 'Weather');
    assert.equal(classifyFeatureGroup('wind_speed', semantic), 'Weather');
    assert.equal(classifyFeatureGroup('day_of_week', semantic), 'Calendar');
    assert.equal(classifyFeatureGroup('custom_event', semantic), 'Calendar');
    assert.equal(classifyFeatureGroup('my_custom_zone', semantic), 'Location');
    assert.equal(classifyFeatureGroup('substation_alpha', semantic), 'Location');
    assert.equal(classifyFeatureGroup('mystery_metric_x', semantic), 'Other');
  });

  it('preserves signed local contributions and aggregates Feature Groups properly', () => {
    const localPayload = {
      shap_contributions: {
        lag_1: 12.0,
        lag_7: -4.0,
        temperature: 6.0,
        customer_id: 99.0,
      },
      feature_values: { lag_1: 120, lag_7: 110, temperature: 31 },
    };
    const rows = normalizeAttributionRows(localPayload, { method: 'shap', isLocal: true });
    assert.equal(rows.some((r) => r.feature === 'customer_id'), false);
    assert.equal(rows.find((r) => r.feature === 'lag_1').direction, 'Pushes Higher');
    assert.equal(rows.find((r) => r.feature === 'lag_7').value, -4.0);
    assert.equal(rows.find((r) => r.feature === 'lag_7').direction, 'Pushes Lower');

    const globalRows = normalizeAttributionRows(
      { feature_importance: { lag_1: 12.0, lag_7: 4.0 } },
      { method: 'shap', isLocal: false },
    );
    assert.equal(globalRows[0].direction, null);

    const groupsSigned = aggregateByFeatureGroup(rows, { signed: true });
    const hist = groupsSigned.find((g) => g.group === 'Historical Demand');
    assert.equal(hist.value, 8.0); // 12 + (-4)
    assert.equal(hist.direction, 'Pushes Higher');

    const groupsGlobal = aggregateByFeatureGroup(rows, { signed: false });
    const histAbs = groupsGlobal.find((g) => g.group === 'Historical Demand');
    assert.equal(histAbs.value, 16.0); // |12| + |-4|
    assert.equal(histAbs.direction, null);
  });

  it('compares SHAP Local and LIME Local accurately with scale disclosure', () => {
    const shapPayload = {
      shap_contributions: { lag_1: 10.0, temperature: -5.0, hour: 2.0 },
    };
    const limePayload = {
      feature_attributions: [
        { rule: 'lag_1 > 50.0', weight: 1.8 },
        { rule: 'temperature > 25.0', weight: -0.9 },
        { rule: 'month <= 6', weight: 0.4 },
      ],
    };
    const cmp = compareShapAndLime(shapPayload, limePayload, { topN: 3 });
    assert.equal(cmp.overlapCount, 2);
    assert.equal(Math.round(cmp.directionMatchPct), 100);
    assert.match(cmp.scaleNote, /scales may differ/i);
  });
});

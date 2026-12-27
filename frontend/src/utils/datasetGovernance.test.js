import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  buildConfirmationTargetOptions,
  buildConfirmationTimeOptions,
  evaluateForecastReadiness,
  formatFrequencyAndChronology,
  shouldRequireMappingConfirmation,
  summarizeSemanticMappings,
} from './datasetGovernance.js';

describe('Phase D datasetGovernance utilities', () => {
  it('groups and sorts all 9 semantic roles with confidence and explanations', () => {
    const items = summarizeSemanticMappings({
      Customer_Email: { column: 'Customer_Email', role: 'ignore_pii', semantic_family: 'pii_personal', confidence: 0.99, reason: 'Email PII excluded' },
      Outlet_ID: { column: 'Outlet_ID', role: 'identifier', semantic_family: 'entity_identifier', confidence: 0.92, reason: 'Store ID excluded' },
      Temp_C: { column: 'Temp_C', role: 'weather', semantic_family: 'weather_climate', confidence: 0.9, reason: 'Temperature feature' },
      Is_Holiday: { column: 'Is_Holiday', role: 'calendar', semantic_family: 'calendar_holiday', confidence: 0.9, reason: 'Holiday flag' },
      City: { column: 'City', role: 'geographic', semantic_family: 'geography', confidence: 0.9, reason: 'City location' },
      Price: { column: 'Price', role: 'numeric_predictor', semantic_family: 'price_cost', confidence: 0.85, reason: 'Unit price' },
      Channel: { column: 'Channel', role: 'categorical_predictor', semantic_family: 'generic_categorical', confidence: 0.8, reason: 'Sales channel' },
      Net_Revenue: { column: 'Net_Revenue', role: 'target', semantic_family: 'retail_target', confidence: 0.88, reason: 'Retail revenue target' },
      Txn_Date: { column: 'Txn_Date', role: 'timestamp', semantic_family: 'date_time', confidence: 0.95, reason: 'Transaction date' },
    });

    assert.equal(items.length, 9);
    assert.deepEqual(
      items.map((x) => x.role),
      ['timestamp', 'target', 'weather', 'calendar', 'numeric_predictor', 'categorical_predictor', 'geographic', 'identifier', 'ignore_pii'],
    );
    assert.equal(items[0].confidencePct, 95);
    assert.equal(items[8].roleLabel, 'PII / Privacy Excluded');
  });

  it('detects confirmation triggers for ambiguous targets and moderate-confidence timestamps/targets', () => {
    const clean = shouldRequireMappingConfirmation({
      is_valid: true,
      is_ambiguous_target: false,
      confirmation_required_columns: [],
      time_candidates: [{ name: 'Date', confidence: 0.95 }],
    });
    assert.equal(clean.required, false);

    const ambig = shouldRequireMappingConfirmation({
      is_valid: true,
      is_ambiguous_target: true,
      ambiguous_targets: ['Net_Revenue', 'Gross_Amount'],
    });
    assert.equal(ambig.required, true);
    assert.equal(ambig.needsTargetConfirmation, true);

    const modTime = shouldRequireMappingConfirmation({
      is_valid: true,
      is_ambiguous_target: false,
      confirmation_required_columns: [{ column: 'Chrono_Key', role: 'timestamp', confidence: 0.61 }],
    });
    assert.equal(modTime.required, true);
    assert.equal(modTime.needsTimeConfirmation, true);
  });

  it('builds deduplicated timestamp and target candidate lists', () => {
    const targets = buildConfirmationTargetOptions(
      { target_candidate_details: [{ name: 'Power_Consumed', confidence: 0.9, reason: 'Electricity usage' }] },
      null,
    );
    assert.equal(targets.length, 1);
    assert.equal(targets[0].name, 'Power_Consumed');

    const times = buildConfirmationTimeOptions(
      { time_column: 'Txn_Date', time_candidates: [{ name: 'Txn_Date', confidence: 0.85 }] },
      ['Txn_Date', 'Net_Revenue', 'Alt_Date'],
    );
    assert.deepEqual(
      times.map((t) => t.name),
      ['Txn_Date', 'Net_Revenue', 'Alt_Date'],
    );
  });

  it('formats frequencies and chronological state clearly', () => {
    const daily = formatFrequencyAndChronology('daily', true, { is_chronological: true, temporal_regularity_ratio: 1.0 });
    assert.equal(daily.label, 'Daily');
    assert.equal(daily.chronologicalText, 'Chronological order verified');
    assert.equal(daily.regularityNote, null);

    const irr = formatFrequencyAndChronology('irregular', false, { is_chronological: false, temporal_regularity_ratio: 0.52, temporal_gap_count: 3 });
    assert.equal(irr.label, 'Irregular');
    assert.match(irr.chronologicalText, /Unsorted/);
    assert.equal(irr.regularityNote, '52% regular spacing (3 gaps)');
  });

  it('blocks unsuitable, unconfirmed, invalid, or unavailable datasets while allowing valid and demo datasets', () => {
    // Demos always allowed cleanly
    const demoCheck = evaluateForecastReadiness({
      activeDataset: { dataset_id: 'demo_retail', is_demo: true, file_available: true },
      selectedDatasetId: 'demo_retail',
      datasetProfile: { dataset_id: 'demo_retail', suitable: true },
    });
    assert.equal(demoCheck.canForecast, true);

    // Unsuitable dataset blocked
    const unsuit = evaluateForecastReadiness({
      activeDataset: { dataset_id: 'u1', file_available: true },
      selectedDatasetId: 'u1',
      datasetProfile: { dataset_id: 'u1', suitable: false, suitability: { classification: 'UNSUITABLE', reasons: ['Minimum 10 observations required.'] } },
    });
    assert.equal(unsuit.canForecast, false);
    assert.match(unsuit.blockingReason, /Minimum 10 observations/);

    // Ambiguous target without confirmation blocked; once confirmed allowed
    const ambigBlocked = evaluateForecastReadiness({
      activeDataset: { dataset_id: 'u2', file_available: true },
      selectedDatasetId: 'u2',
      datasetProfile: { dataset_id: 'u2', suitable: true, is_ambiguous_target: true, ambiguous_targets: ['A', 'B'] },
    });
    assert.equal(ambigBlocked.canForecast, false);

    const ambigConfirmed = evaluateForecastReadiness({
      activeDataset: { dataset_id: 'u2', file_available: true },
      selectedDatasetId: 'u2',
      datasetProfile: { dataset_id: 'u2', suitable: true, is_ambiguous_target: true, ambiguous_targets: ['A', 'B'] },
      confirmedMappings: { u2: { target: 'A', timeColumn: 'Date' } },
    });
    assert.equal(ambigConfirmed.canForecast, true);

    // Pending confirmation modal blocks forecast
    const pendingConf = evaluateForecastReadiness({
      activeDataset: { dataset_id: 'u3', file_available: true },
      selectedDatasetId: 'u3',
      uploadTargetConfirmation: { datasetId: 'u3' },
    });
    assert.equal(pendingConf.canForecast, false);
  });
});

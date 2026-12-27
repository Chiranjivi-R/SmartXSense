/**
 * Pure presentation and readiness-governance helpers for Phase D dynamic dataset confirmation UI.
 *
 * Consumes authoritative backend validation, suitability, and Phase B/C semantic mapping payloads
 * without duplicating backend classification logic.
 */

export const SEMANTIC_ROLE_META = {
  timestamp: { label: 'Timestamp', group: 'core', tone: 'info' },
  target: { label: 'Forecast Target', group: 'core', tone: 'success' },
  weather: { label: 'Weather Feature', group: 'predictors', tone: 'info' },
  calendar: { label: 'Calendar / Holiday', group: 'predictors', tone: 'secondary' },
  numeric_predictor: { label: 'Numeric Predictor', group: 'predictors', tone: 'primary' },
  categorical_predictor: { label: 'Categorical Predictor', group: 'predictors', tone: 'secondary' },
  geographic: { label: 'Geographic Scope', group: 'geography', tone: 'teal' },
  identifier: { label: 'Identifier (Excluded)', group: 'excluded', tone: 'warning' },
  ignore_pii: { label: 'PII / Privacy Excluded', group: 'excluded', tone: 'danger' },
};

const ROLE_DISPLAY_ORDER = [
  'timestamp',
  'target',
  'weather',
  'calendar',
  'numeric_predictor',
  'categorical_predictor',
  'geographic',
  'identifier',
  'ignore_pii',
];

/**
 * Group backend `semantic_mappings` into sorted UI items preserving confidence and concise reasons.
 *
 * @param {Record<string, object>|null|undefined} semanticMappings
 * @returns {Array<object>}
 */
export function summarizeSemanticMappings(semanticMappings) {
  if (!semanticMappings || typeof semanticMappings !== 'object') {
    return [];
  }

  const items = Object.entries(semanticMappings).map(([colKey, info]) => {
    const entry = info && typeof info === 'object' ? info : {};
    const rawRole = String(entry.role || 'numeric_predictor').toLowerCase();
    const meta = SEMANTIC_ROLE_META[rawRole] || {
      label: rawRole.replace(/_/g, ' '),
      group: 'predictors',
      tone: 'primary',
    };
    const confidence = typeof entry.confidence === 'number' ? Math.max(0, Math.min(1, entry.confidence)) : null;

    return {
      column: String(entry.column || colKey),
      role: rawRole,
      roleLabel: meta.label,
      group: meta.group,
      tone: meta.tone,
      semanticFamily: entry.semantic_family || rawRole,
      confidence,
      confidencePct: confidence !== null ? Math.round(confidence * 100) : null,
      reason: entry.reason || '',
      requiresConfirmation: Boolean(entry.requires_confirmation),
      validationStatus: entry.validation_status || 'validated',
    };
  });

  items.sort((a, b) => {
    const idxA = ROLE_DISPLAY_ORDER.indexOf(a.role);
    const idxB = ROLE_DISPLAY_ORDER.indexOf(b.role);
    const orderA = idxA === -1 ? 99 : idxA;
    const orderB = idxB === -1 ? 99 : idxB;
    if (orderA !== orderB) return orderA - orderB;
    return a.column.localeCompare(b.column);
  });

  return items;
}

/**
 * Determine if backend validation requires explicit user confirmation for timestamp and/or target.
 *
 * @param {object|null} validation
 * @param {object|null} errData
 * @returns {{ required: boolean, needsTargetConfirmation: boolean, needsTimeConfirmation: boolean, reasons: string[] }}
 */
export function shouldRequireMappingConfirmation(validation, errData = null) {
  const v = validation && typeof validation === 'object' ? validation : {};
  const e = errData && typeof errData === 'object' ? errData : {};

  const confirmCols = Array.isArray(v.confirmation_required_columns) ? v.confirmation_required_columns : [];
  const timeConfirm = confirmCols.some((c) => String(c?.role || '').toLowerCase() === 'timestamp');
  const targetConfirmFromCols = confirmCols.some((c) => String(c?.role || '').toLowerCase() === 'target');

  const needsTargetConfirmation = Boolean(
    v.is_ambiguous_target || e.requires_target_selection || targetConfirmFromCols,
  );
  const topTimeConf = Array.isArray(v.time_candidates) && v.time_candidates[0]
    ? v.time_candidates[0].confidence
    : null;
  const needsTimeConfirmation = Boolean(
    timeConfirm || (Array.isArray(v.time_candidates) && v.time_candidates.length > 1 && typeof topTimeConf === 'number' && topTimeConf < 0.70),
  );

  const reasons = [];
  if (needsTargetConfirmation) {
    reasons.push(
      e.actionable_hint
        || (Array.isArray(v.ambiguous_targets) && v.ambiguous_targets.length > 1
          ? `Multiple plausible target variables detected (${v.ambiguous_targets.join(', ')}). Confirm the target to forecast.`
          : 'Target column mapping requires user confirmation before forecasting.'),
    );
  }
  if (needsTimeConfirmation) {
    reasons.push('Timestamp column mapping has moderate confidence or multiple candidates. Confirm the date/time column.');
  }

  return {
    required: needsTargetConfirmation || needsTimeConfirmation,
    needsTargetConfirmation,
    needsTimeConfirmation,
    reasons,
  };
}

/**
 * Format candidate target options from backend validation/error payloads without inventing columns.
 *
 * @param {object|null} validation
 * @param {object|null} errData
 * @returns {Array<object>}
 */
export function buildConfirmationTargetOptions(validation, errData = null) {
  const details = validation?.target_candidate_details || errData?.target_candidates;
  if (Array.isArray(details) && details.length > 0 && typeof details[0] === 'object') {
    return details;
  }
  const rawNames = errData?.ambiguous_targets || validation?.ambiguous_targets || validation?.target_candidates || [];
  return rawNames.map((n) => ({
    name: String(n),
    confidence: null,
    reason: 'Plausible numeric forecasting target',
    sample_values: [],
  }));
}

/**
 * Format candidate timestamp options from backend validation/detail payloads.
 *
 * @param {object|null} validation
 * @param {string[]|null} allColumns
 * @returns {Array<object>}
 */
export function buildConfirmationTimeOptions(validation, allColumns = null) {
  const seen = new Set();
  const options = [];
  const rawCands = Array.isArray(validation?.time_candidates) ? validation.time_candidates : [];

  for (const item of rawCands) {
    const name = typeof item === 'object' ? String(item.name || '') : String(item || '');
    if (!name || seen.has(name)) continue;
    seen.add(name);
    options.push(
      typeof item === 'object'
        ? { name, confidence: item.confidence ?? null, reason: item.reason || 'Detected timestamp candidate', sample_values: item.sample_values || [] }
        : { name, confidence: null, reason: 'Detected timestamp candidate', sample_values: [] },
    );
  }

  if (validation?.time_column && !seen.has(validation.time_column)) {
    seen.add(validation.time_column);
    options.unshift({
      name: validation.time_column,
      confidence: null,
      reason: 'Currently selected timestamp column',
      sample_values: [],
    });
  }

  if (Array.isArray(allColumns)) {
    for (const col of allColumns) {
      const name = String(col || '');
      if (!name || seen.has(name)) continue;
      seen.add(name);
      options.push({
        name,
        confidence: null,
        reason: 'Dataset column (manual override)',
        sample_values: [],
      });
    }
  }

  return options;
}

/**
 * Format detected frequency and chronological status cleanly for display.
 *
 * @param {string|null|undefined} temporalFrequency
 * @param {boolean|null|undefined} isChronological
 * @param {object|null|undefined} dataQualitySummary
 * @returns {{ label: string, chronologicalText: string, regularityNote: string|null }}
 */
export function formatFrequencyAndChronology(temporalFrequency, isChronological, dataQualitySummary = null) {
  const rawFreq = String(temporalFrequency || 'unknown').trim().toLowerCase();
  const labelMap = {
    '15min': '15-Minute',
    '30min': '30-Minute',
    h: 'Hourly',
    hourly: 'Hourly',
    d: 'Daily',
    daily: 'Daily',
    w: 'Weekly',
    weekly: 'Weekly',
    ms: 'Monthly',
    monthly: 'Monthly',
    quarterly: 'Quarterly',
    yearly: 'Yearly',
    irregular: 'Irregular',
    unknown: 'Unknown',
  };
  const label = labelMap[rawFreq] || rawFreq;
  const chronoKnown = typeof isChronological === 'boolean' || typeof dataQualitySummary?.is_chronological === 'boolean';
  const chronoFlag = typeof isChronological === 'boolean' ? isChronological : dataQualitySummary?.is_chronological;
  const chronologicalText = !chronoKnown
    ? 'Chronology check pending'
    : chronoFlag
    ? 'Chronological order verified'
    : 'Unsorted (auto-sorted in preprocessing)';

  let regularityNote = null;
  if (dataQualitySummary && typeof dataQualitySummary.temporal_regularity_ratio === 'number' && dataQualitySummary.temporal_regularity_ratio < 0.90) {
    const pct = Math.round(dataQualitySummary.temporal_regularity_ratio * 100);
    const gaps = dataQualitySummary.temporal_gap_count || 0;
    regularityNote = `${pct}% regular spacing${gaps > 0 ? ` (${gaps} gap${gaps === 1 ? '' : 's'})` : ''}`;
  }

  return { label, chronologicalText, regularityNote };
}

/**
 * Single authoritative frontend check before launching a forecast on an active dataset.
 * Never blocks healthy retail/electricity demo workflows.
 *
 * @param {object} params
 * @returns {{ canForecast: boolean, blockingReason: string|null }}
 */
export function evaluateForecastReadiness({
  activeDataset = null,
  selectedDatasetId = null,
  datasetProfile = null,
  uploadValidation = null,
  uploadTargetConfirmation = null,
  selectedTargetOverride = null,
  confirmedMappings = null,
} = {}) {
  if (activeDataset && activeDataset.file_available === false) {
    return {
      canForecast: false,
      blockingReason: activeDataset.unavailable_reason
        || `Dataset "${activeDataset.filename || selectedDatasetId}" is unavailable. Please re-upload this file.`,
    };
  }

  if (
    uploadTargetConfirmation
    && uploadTargetConfirmation.datasetId
    && selectedDatasetId
    && uploadTargetConfirmation.datasetId === selectedDatasetId
  ) {
    return {
      canForecast: false,
      blockingReason: 'Required timestamp/target confirmation is pending for this dataset. Confirm your column mapping first.',
    };
  }

  if (
    uploadValidation
    && uploadValidation.dataset_id
    && selectedDatasetId
    && uploadValidation.dataset_id === selectedDatasetId
    && uploadValidation.is_valid === false
  ) {
    return {
      canForecast: false,
      blockingReason: uploadValidation.explanation
        || (uploadValidation.validation_logs || []).join(' ')
        || 'Dataset validation failed. Resolve the reported schema issues before forecasting.',
    };
  }

  const isDemo = Boolean(activeDataset?.is_demo || selectedDatasetId === 'demo_retail' || selectedDatasetId === 'demo_electricity');
  if (!isDemo && datasetProfile && (!selectedDatasetId || !datasetProfile.dataset_id || datasetProfile.dataset_id === selectedDatasetId)) {
    if (datasetProfile.suitable === false || datasetProfile.suitability?.classification === 'UNSUITABLE') {
      const reasons = datasetProfile.suitability?.reasons;
      return {
        canForecast: false,
        blockingReason: (Array.isArray(reasons) && reasons.length > 0 ? reasons.join(' ') : null)
          || datasetProfile.explanation
          || 'Dataset is unsuitable for forecasting.',
      };
    }

    const dsConfirmedTarget = confirmedMappings?.[selectedDatasetId]?.target || selectedTargetOverride;
    if (datasetProfile.is_ambiguous_target && !dsConfirmedTarget) {
      return {
        canForecast: false,
        blockingReason: `Multiple plausible targets detected (${(datasetProfile.ambiguous_targets || []).join(', ')}). Confirm the target column in Dataset Intelligence before forecasting.`,
      };
    }
  }

  return { canForecast: true, blockingReason: null };
}

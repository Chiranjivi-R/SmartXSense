/**
 * Shared pure utilities for SmartXSense Explainability (XAI) views.
 *
 * Keeps both Forecasting -> Explainability (XAI) and Sidebar -> Explainability
 * grounded in actual backend attribution payloads without duplicating grouping,
 * PII filtering, signed-contribution formatting, or SHAP vs LIME alignment logic.
 */

export const LIME_SUPPORTED_MODELS = ['random_forest', 'xgboost', 'trend_xgboost'];

export const XAI_PII_FORBIDDEN_FEATURES = new Set([
  'customer_id',
  'customer_name',
  'first_name',
  'last_name',
  'date_of_birth',
  'dob',
  'order_id',
  'postal_code',
]);

export const FEATURE_GROUP_ORDER = [
  'Historical Demand',
  'Weather',
  'Calendar',
  'Location',
  'Other',
];

export const FEATURE_GROUP_COLORS = {
  'Historical Demand': '#38BDF8',
  Weather: '#06B6D4',
  Calendar: '#818CF8',
  Location: '#10B981',
  Other: '#94A3B8',
};

const WEATHER_KEYWORDS = [
  'temp', 'temperature', 'humidity', 'wind', 'rain', 'precip', 'precipitation',
  'pressure', 'cloud', 'dew', 'heat_index', 'solar', 'irradiance', 'weather',
];

const CALENDAR_KEYWORDS = [
  'hour', 'day', 'weekday', 'day_of_week', 'day_of_year', 'weekend', 'is_weekend',
  'month', 'quarter', 'year', 'week', 'holiday', 'season', 'is_holiday',
  'day_before_holiday', 'day_after_holiday', 'sin_hour', 'cos_hour',
  'sin_day', 'cos_day', 'sin_month', 'cos_month', 'dayofweek', 'dayofyear',
];

const LOCATION_KEYWORDS = [
  'region', 'state', 'city', 'district', 'country', 'location', 'zone',
  'substation', 'store', 'branch', 'station', 'grid', 'site', 'area',
];

const HISTORICAL_DEMAND_KEYWORDS = [
  'lag_', 'rolling_', 'ema_', 'ewm_', 'diff_', 'pct_change',
  'baseline_trend', 'residual_ar_correction', 'moving_avg',
];

export function isLimeSupportedModel(modelName) {
  return LIME_SUPPORTED_MODELS.includes(String(modelName || '').toLowerCase().trim());
}

export function formatFeatureLabel(name) {
  return String(name || '')
    .replace(/_/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function isPiiOrIdentifier(label) {
  const raw = String(label || '').trim().toLowerCase();
  if (!raw) return false;
  const normalized = raw.replace(/\s+/g, '_');
  if (XAI_PII_FORBIDDEN_FEATURES.has(normalized)) return true;

  for (const tok of XAI_PII_FORBIDDEN_FEATURES) {
    const pattern = tok
      .split('_')
      .map((part) => part.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
      .join('[\\s_]');
    const regex = new RegExp(`(?<![a-z0-9_])${pattern}(?![a-z0-9_])`, 'i');
    if (regex.test(raw)) return true;
  }
  return false;
}

/**
 * Extract the base feature column name from a LIME rule string such as:
 *   "10.00 < lag_7 <= 20.00" -> "lag_7"
 *   "temperature > 25.4"      -> "temperature"
 */
export function extractFeatureNameFromRule(rule) {
  const raw = String(rule || '').trim();
  if (!raw) return '';
  // Remove numeric bounds and comparison operators around the feature token
  const stripped = raw
    .replace(/^-?\d+(?:\.\d+)?\s*(?:<=|>=|<|>|=)\s*/, '')
    .replace(/\s*(?:<=|>=|<|>|!=|=)\s*-?\d+(?:\.\d+)?\s*$/, '')
    .trim();
  return stripped || raw;
}

/**
 * Deterministically classify a feature into one of the five supported groups,
 * reusing Phase B/C `semantic_mappings` when present and falling back strictly
 * to clear token/prefix rules. Unclassified features map to "Other".
 */
export function classifyFeatureGroup(featureName, semanticMappings = null) {
  const baseName = extractFeatureNameFromRule(featureName);
  const lower = baseName.toLowerCase().trim();
  if (!lower) return 'Other';

  // 1. Historical engineered demand / time-series signals
  if (
    HISTORICAL_DEMAND_KEYWORDS.some((kw) => lower.includes(kw))
    || /^lag\d+$/.test(lower)
    || /^roll(ing)?\d+/.test(lower)
  ) {
    return 'Historical Demand';
  }

  // 2. Reuse Phase B/C semantic_mappings if available
  if (semanticMappings && typeof semanticMappings === 'object') {
    const direct = semanticMappings[baseName] || semanticMappings[lower];
    const matchEntry = direct || Object.entries(semanticMappings).find(
      ([col]) => String(col).toLowerCase().trim() === lower,
    )?.[1];
    if (matchEntry && typeof matchEntry === 'object') {
      const role = String(matchEntry.role || '').toLowerCase();
      const family = String(matchEntry.semantic_family || '').toLowerCase();
      if (role === 'weather' || family.includes('weather')) return 'Weather';
      if (role === 'calendar' || family.includes('calendar') || role === 'timestamp') return 'Calendar';
      if (role === 'geographic' || family.includes('geo')) return 'Location';
    }
  }

  // 3. Token-based deterministic rules (strict word/underscore boundary checks)
  const tokens = lower.split(/[^a-z0-9]+/).filter(Boolean);
  if (WEATHER_KEYWORDS.some((kw) => lower === kw || tokens.includes(kw) || lower.startsWith(`${kw}_`))) {
    return 'Weather';
  }
  if (CALENDAR_KEYWORDS.some((kw) => lower === kw || tokens.includes(kw) || lower.startsWith(`${kw}_`))) {
    return 'Calendar';
  }
  if (LOCATION_KEYWORDS.some((kw) => lower === kw || tokens.includes(kw) || lower.startsWith(`${kw}_`))) {
    return 'Location';
  }

  return 'Other';
}

export function formatXaiNumber(val, decimals = 4) {
  const num = Number(val);
  if (!Number.isFinite(num)) return '—';
  if (Math.abs(num) >= 1000) return num.toLocaleString('en-US', { maximumFractionDigits: 2 });
  return num.toFixed(decimals);
}

export function formatDirection(val) {
  const num = Number(val);
  if (!Number.isFinite(num) || Math.abs(num) < 1e-12) return 'Neutral';
  return num > 0 ? 'Pushes Higher' : 'Pushes Lower';
}

/**
 * Normalize global or local SHAP / LIME backend payloads into a unified list of
 * attribution rows sorted by absolute magnitude descending.
 */
export function normalizeAttributionRows(payload, { method = 'shap', isLocal = false, semanticMappings = null } = {}) {
  if (!payload || typeof payload !== 'object') return [];
  const featureValues = (payload.feature_values && typeof payload.feature_values === 'object')
    ? payload.feature_values
    : {};

  let rawRows = [];

  if (method === 'lime' && Array.isArray(payload.feature_attributions) && payload.feature_attributions.length > 0) {
    rawRows = payload.feature_attributions.map((item) => {
      const rule = String(item.rule || item.feature || '');
      const baseFeature = extractFeatureNameFromRule(rule);
      const val = Number(item.weight ?? item.contribution ?? item.importance ?? 0);
      return {
        feature: baseFeature,
        rawLabel: rule,
        displayName: rule,
        value: val,
        featureValue: featureValues[baseFeature] ?? null,
      };
    });
  } else if (isLocal && payload.shap_contributions && typeof payload.shap_contributions === 'object') {
    rawRows = Object.entries(payload.shap_contributions).map(([feature, val]) => ({
      feature,
      rawLabel: feature,
      displayName: formatFeatureLabel(feature),
      value: Number(val),
      featureValue: featureValues[feature] ?? null,
    }));
  } else if (isLocal && Array.isArray(payload.features) && payload.features.length > 0) {
    rawRows = payload.features.map((item) => {
      const feature = String(item.feature || item.name || '');
      const val = Number(item.contribution ?? item.shap_value ?? item.importance ?? item.value ?? 0);
      return {
        feature,
        rawLabel: feature,
        displayName: formatFeatureLabel(feature),
        value: val,
        featureValue: featureValues[feature] ?? null,
      };
    });
  } else if (payload.feature_importance && typeof payload.feature_importance === 'object' && Object.keys(payload.feature_importance).length > 0) {
    rawRows = Object.entries(payload.feature_importance).map(([feature, val]) => {
      const num = Number(val);
      return {
        feature,
        rawLabel: feature,
        displayName: formatFeatureLabel(feature),
        value: isLocal ? num : Math.abs(num),
        featureValue: featureValues[feature] ?? null,
      };
    });
  } else if (Array.isArray(payload.features) && payload.features.length > 0) {
    rawRows = payload.features.map((item) => {
      const feature = String(item.feature || item.name || '');
      const num = Number(item.contribution ?? item.importance ?? item.shap_value ?? item.value ?? 0);
      return {
        feature,
        rawLabel: feature,
        displayName: formatFeatureLabel(feature),
        value: isLocal ? num : Math.abs(num),
        featureValue: featureValues[feature] ?? null,
      };
    });
  } else if (Array.isArray(payload.feature_importances) && payload.feature_importances.length > 0) {
    rawRows = payload.feature_importances.map((item) => {
      const feature = String(item.feature || item.name || '');
      const num = Number(item.importance ?? 0);
      return {
        feature,
        rawLabel: feature,
        displayName: formatFeatureLabel(feature),
        value: isLocal ? num : Math.abs(num),
        featureValue: featureValues[feature] ?? null,
      };
    });
  }

  const filtered = rawRows
    .filter((row) => row.feature && Number.isFinite(row.value) && !isPiiOrIdentifier(row.rawLabel) && !isPiiOrIdentifier(row.feature))
    .map((row) => ({
      ...row,
      absValue: Math.abs(row.value),
      direction: isLocal ? formatDirection(row.value) : null,
      group: classifyFeatureGroup(row.feature, semanticMappings),
    }));

  const totalAbs = filtered.reduce((acc, row) => acc + row.absValue, 0);
  filtered.sort((a, b) => b.absValue - a.absValue);

  return filtered.map((row) => ({
    ...row,
    sharePct: totalAbs > 0 ? (row.absValue / totalAbs) * 100 : 0,
  }));
}

/**
 * Aggregate normalized attribution rows by Feature Group.
 * Uses signed sum for local explanations and absolute sum for global SHAP.
 */
export function aggregateByFeatureGroup(rows, { signed = false } = {}) {
  if (!Array.isArray(rows) || rows.length === 0) return [];
  const buckets = new Map();

  for (const row of rows) {
    const grp = FEATURE_GROUP_ORDER.includes(row.group) ? row.group : 'Other';
    if (!buckets.has(grp)) {
      buckets.set(grp, { group: grp, value: 0, absTotal: 0, featureCount: 0, features: [] });
    }
    const bucket = buckets.get(grp);
    bucket.value += signed ? Number(row.value || 0) : Math.abs(Number(row.value || 0));
    bucket.absTotal += Math.abs(Number(row.value || 0));
    bucket.featureCount += 1;
    bucket.features.push(row.feature);
  }

  const items = Array.from(buckets.values()).map((bucket) => ({
    group: bucket.group,
    displayName: bucket.group,
    feature: bucket.group,
    value: bucket.value,
    absValue: Math.abs(bucket.value),
    absTotal: bucket.absTotal,
    direction: signed ? formatDirection(bucket.value) : null,
    featureCount: bucket.featureCount,
    features: bucket.features,
  }));

  const denom = items.reduce((acc, item) => acc + item.absValue, 0);
  items.sort((a, b) => b.absValue - a.absValue);

  return items.map((item) => ({
    ...item,
    sharePct: denom > 0 ? (item.absValue / denom) * 100 : 0,
  }));
}

/**
 * Compare SHAP Local and LIME Local on the exact same dataset, model, and sample.
 * Computes overlap and directional agreement strictly from actual returned values.
 */
export function compareShapAndLime(shapPayload, limePayload, { semanticMappings = null, topN = 10 } = {}) {
  const shapRows = normalizeAttributionRows(shapPayload, { method: 'shap', isLocal: true, semanticMappings });
  const limeRows = normalizeAttributionRows(limePayload, { method: 'lime', isLocal: true, semanticMappings });

  const shapTop = shapRows.slice(0, topN);
  const limeTop = limeRows.slice(0, topN);

  const shapMap = new Map(shapRows.map((r) => [r.feature.toLowerCase(), r]));
  const limeMap = new Map(limeRows.map((r) => [r.feature.toLowerCase(), r]));

  const shapTopKeys = new Set(shapTop.map((r) => r.feature.toLowerCase()));
  const limeTopKeys = new Set(limeTop.map((r) => r.feature.toLowerCase()));

  let overlapCount = 0;
  let directionMatches = 0;
  const alignedFeatures = new Set([...shapTopKeys, ...limeTopKeys]);

  for (const key of shapTopKeys) {
    if (limeTopKeys.has(key)) {
      overlapCount += 1;
    }
  }

  const comparisonRows = Array.from(alignedFeatures).map((key) => {
    const s = shapMap.get(key) || null;
    const l = limeMap.get(key) || null;
    const bothPresent = Boolean(s && l);
    let directionMatch = null;
    if (bothPresent) {
      const sSign = Math.sign(s.value);
      const lSign = Math.sign(l.value);
      directionMatch = sSign === lSign;
      if (directionMatch) directionMatches += 1;
    }
    return {
      feature: (s || l).feature,
      displayName: formatFeatureLabel((s || l).feature),
      group: (s || l).group,
      shapValue: s ? s.value : null,
      shapDirection: s ? s.direction : '—',
      limeValue: l ? l.value : null,
      limeRule: l ? l.rawLabel : null,
      limeDirection: l ? l.direction : '—',
      directionMatch,
      inBothTop: shapTopKeys.has(key) && limeTopKeys.has(key),
    };
  });

  comparisonRows.sort((a, b) => {
    const aScore = (a.inBothTop ? 1 : 0);
    const bScore = (b.inBothTop ? 1 : 0);
    if (aScore !== bScore) return bScore - aScore;
    return Math.abs(b.shapValue ?? 0) - Math.abs(a.shapValue ?? 0);
  });

  const sharedCount = comparisonRows.filter((r) => r.directionMatch !== null).length;
  const minTop = Math.min(shapTop.length, limeTop.length);

  return {
    rows: comparisonRows,
    overlapCount,
    topPoolSize: minTop,
    overlapPct: minTop > 0 ? (overlapCount / minTop) * 100 : null,
    sharedCount,
    directionMatchPct: sharedCount > 0 ? (directionMatches / sharedCount) * 100 : null,
    scaleNote: 'SHAP uses exact game-theoretic Shapley contributions relative to the model base value, while LIME fits a local linear surrogate around the sample. Absolute magnitudes and scales may differ between methods.',
  };
}

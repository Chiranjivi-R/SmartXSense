/**
 * Pure display helpers for Phase 3 Future Horizon UI improvements.
 * Controls only the historical observations shown on the chart; never modifies
 * backend data, model inputs, forecast predictions, or metrics.
 */

const MODEL_DISPLAY_NAMES = {
  naive: 'Naive',
  seasonal_naive: 'Seasonal Naive',
  arima: 'ARIMA',
  sarima: 'SARIMA',
  random_forest: 'Random Forest',
  xgboost: 'XGBoost',
  trend_xgboost: 'Trend XGBoost',
  lstm: 'LSTM',
  cnn_lstm: 'CNN-LSTM',
  hybrid: 'Hybrid',
};

export function formatModelDisplayName(modelName) {
  const key = String(modelName || '').toLowerCase().trim();
  if (!key) return 'Model';
  if (MODEL_DISPLAY_NAMES[key]) return MODEL_DISPLAY_NAMES[key];
  return key
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

/**
 * Adaptive historical window rule based strictly on selected forecast horizon:
 * - 1-14 steps:  last 7 observations
 * - 15-30 steps: last 14 observations
 * - >30 steps:   last 30 observations
 */
export function getFutureHistoricalWindow(horizon) {
  const h = Number(horizon);
  if (!Number.isFinite(h) || h <= 14) return 7;
  if (h <= 30) return 14;
  return 30;
}

/**
 * Slice the historical tail to the adaptive window while preserving chronological order.
 * If fewer observations are available than the requested window, returns all available rows.
 */
export function sliceFutureHistoricalTail(historicalTail, horizon) {
  if (!Array.isArray(historicalTail) || historicalTail.length === 0) return [];
  const windowSize = getFutureHistoricalWindow(horizon);
  if (historicalTail.length <= windowSize) return historicalTail;
  return historicalTail.slice(historicalTail.length - windowSize);
}

/**
 * Format the selected model's artifact status without misrepresenting availability
 * as model accuracy or forecasting success.
 */
export function formatFutureModelStatus(modelName, artifact) {
  if (!artifact || !artifact.source) return null;
  const label = formatModelDisplayName(modelName);
  const src = String(artifact.source).toLowerCase().trim();
  const status = (src.includes('reused') || src.includes('loaded') || src.includes('artifact') || src.includes('cache'))
    ? 'Loaded'
    : 'Trained';
  return `${label} – ${status}`;
}

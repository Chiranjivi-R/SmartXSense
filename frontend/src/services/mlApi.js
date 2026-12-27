/**
 * API client service for SmartXSense ML Forecasting and Explainability endpoints.
 */

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:5000';

export const DOMAIN_FEATURE_ARTIFACTS = {
  retail: 'ml_engine/data/features/retail/features_1c0c92ff-264e-4398-b83c-e0e082b956b4',
  electricity: 'ml_engine/data/features/electricity/features_23889e57-aa6d-4a50-930c-874f6a963a25',
};

export const FUTURE_HORIZON_PRESETS = {
  retail: [7, 14, 30, 60, 90],
  electricity: [24, 48, 168, 336, 720],
};

export const FREQUENCY_HORIZON_PRESETS = {
  '15min': [24, 96, 288, 672],
  '30min': [12, 48, 144, 336],
  h: [24, 48, 168, 336, 720],
  hourly: [24, 48, 168, 336, 720],
  D: [7, 14, 30, 60, 90],
  daily: [7, 14, 30, 60, 90],
  W: [4, 8, 12, 26, 52],
  weekly: [4, 8, 12, 26, 52],
  MS: [3, 6, 12, 24],
  monthly: [3, 6, 12, 24],
};

export function formatHorizonPresetLabel(h, freq) {
  if (freq === 'h' || freq === 'hourly') {
    if (h === 24) return '24h (1d)';
    if (h === 48) return '48h (2d)';
    if (h === 168) return '7d (168h)';
    if (h === 336) return '14d (336h)';
    if (h === 720) return '30d (720h)';
    return `${h}h`;
  }
  if (freq === '15min') return h === 96 ? '1d (96×15m)' : `${h}×15m`;
  if (freq === '30min') return h === 48 ? '1d (48×30m)' : `${h}×30m`;
  if (freq === 'W' || freq === 'weekly') return `${h}w`;
  if (freq === 'MS' || freq === 'monthly') return `${h}m`;
  return `${h}d`;
}

export function horizonStepLabel(freq, domain) {
  if (freq === '15min') return '15-min steps';
  if (freq === '30min') return '30-min steps';
  if (freq === 'D' || freq === 'daily') return 'Daily steps';
  if (freq === 'W' || freq === 'weekly') return 'Weekly steps';
  if (freq === 'MS' || freq === 'monthly') return 'Monthly steps';
  if (freq === 'h' || freq === 'hourly') return 'Hourly steps';
  return domain === 'electricity' ? 'Hourly steps' : 'Daily steps';
}

export const FUTURE_SUPPORTED_MODELS = {
  retail: ['random_forest', 'xgboost', 'hybrid'],
  electricity: ['random_forest', 'xgboost', 'trend_xgboost', 'arima', 'sarima', 'hybrid'],
};

async function parseJsonResponse(response) {
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error(
      response.ok
        ? 'Received an invalid response from the SmartXSense backend.'
        : `Request failed with status ${response.status}`,
    );
  }
  if (!response.ok || data.status === 'error') {
    const baseMessage = data.message || `Request failed with status ${response.status}`;
    const schemaEntries = Array.isArray(data.errors?.schema)
      ? data.errors.schema.filter((item) => item && item !== baseMessage && item !== 'Schema validation failed')
      : [];
    const schemaMsg = schemaEntries.length > 0 ? ` ${schemaEntries.join(' ')}` : '';
    const hint = data.errors?.actionable_hint ? ` ${data.errors.actionable_hint}` : '';
    const statusPrefix = !response.ok ? `HTTP ${response.status} — ` : '';
    const err = new Error(`${statusPrefix}${baseMessage}${schemaMsg}${hint}`);
    err.schemaErrors = schemaEntries;
    err.status = response.status;
    err.data = data.data;
    err.errors = data.errors;
    err.raw = data;
    throw err;
  }
  return data.data;
}


let isRefreshing = false;
let refreshPromise = null;

export async function refreshAccessToken() {
  const refreshToken = typeof window !== 'undefined' ? window.localStorage.getItem('smartxsense_refresh_token') : null;
  if (!refreshToken) return null;

  if (isRefreshing && refreshPromise) {
    return refreshPromise;
  }

  isRefreshing = true;
  refreshPromise = (async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/auth/refresh`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ refresh_token: refreshToken }),
      });
      if (!response.ok) {
        throw new Error('Refresh failed');
      }
      const data = await response.json();
      const newAccessToken = data?.data?.access_token;
      if (newAccessToken && typeof window !== 'undefined') {
        window.localStorage.setItem('smartxsense_access_token', newAccessToken);
        window.dispatchEvent(new CustomEvent('smartxsense:token-refreshed', { detail: { accessToken: newAccessToken } }));
        return newAccessToken;
      }
      throw new Error('No access token in refresh response');
    } catch {
      if (typeof window !== 'undefined') {
        window.localStorage.removeItem('smartxsense_access_token');
        window.localStorage.removeItem('smartxsense_refresh_token');
        window.dispatchEvent(new CustomEvent('smartxsense:session-expired'));
      }
      return null;
    } finally {
      isRefreshing = false;
      refreshPromise = null;
    }
  })();

  return refreshPromise;
}

export async function fetchAuthenticatedUser(accessToken) {
  if (!accessToken) return null;
  const response = await fetch(`${API_BASE_URL}/api/v1/auth/me`, {
    headers: { Authorization: `Bearer ${accessToken}` },
  });
  return parseJsonResponse(response);
}

export async function login({ email, password }) {
  const response = await fetch(`${API_BASE_URL}/api/v1/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  return parseJsonResponse(response);
}

function resolveCurrentToken(accessToken) {
  if (typeof window !== 'undefined') {
    const stored = window.localStorage.getItem('smartxsense_access_token');
    if (stored) return stored;
  }
  return accessToken || null;
}

/**
 * Authenticated fetch wrapper:
 * - Always prefers the latest stored access token (post-refresh safe).
 * - On HTTP 401 with an active token, refreshes once via single-flight refreshAccessToken()
 *   and retries exactly once (never loops).
 * - Optional AbortController timeout prevents requests from hanging indefinitely.
 */
export async function authenticatedFetch(url, options = {}, accessToken = null, { timeoutMs = 0 } = {}) {
  const send = async (tokenToUse) => {
    const baseHeaders = { ...(options.headers || {}) };
    if (tokenToUse) {
      baseHeaders.Authorization = `Bearer ${tokenToUse}`;
    }
    const controller = timeoutMs > 0 ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
    try {
      return await fetch(url, {
        ...options,
        headers: baseHeaders,
        signal: controller ? controller.signal : options.signal,
      });
    } catch (err) {
      if (err && err.name === 'AbortError') {
        const secs = Math.round(timeoutMs / 1000);
        const timeoutErr = new Error(`Request timed out after ${secs}s. Please try again or choose a shorter horizon.`);
        timeoutErr.isTimeout = true;
        throw timeoutErr;
      }
      throw err;
    } finally {
      if (timer) clearTimeout(timer);
    }
  };

  const token = resolveCurrentToken(accessToken);
  let response = await send(token);

  if (response.status === 401 && token) {
    const refreshedToken = await refreshAccessToken();
    if (refreshedToken) {
      response = await send(refreshedToken);
    }
  }

  return response;
}

export async function fetchDatasets({ domain, accessToken } = {}) {
  const params = new URLSearchParams();
  if (domain) params.set('domain', domain);
  const query = params.toString();
  const url = `${API_BASE_URL}/api/v1/datasets${query ? `?${query}` : ''}`;
  const response = await authenticatedFetch(url, {}, accessToken);
  return parseJsonResponse(response);
}

export async function uploadDataset({ file, domain, accessToken }) {
  const form = new FormData();
  form.append('file', file);
  form.append('domain', domain);
  const response = await authenticatedFetch(
    `${API_BASE_URL}/api/v1/datasets/upload`,
    { method: 'POST', body: form },
    accessToken,
  );
  return parseJsonResponse(response);
}

export async function getDatasetDetail({ datasetId, accessToken, previewRows = 5 }) {
  const response = await authenticatedFetch(
    `${API_BASE_URL}/api/v1/datasets/${datasetId}?preview_rows=${previewRows}`,
    {},
    accessToken,
  );
  return parseJsonResponse(response);
}

export async function deleteDataset({ datasetId, accessToken }) {
  const response = await authenticatedFetch(
    `${API_BASE_URL}/api/v1/datasets/${datasetId}`,
    { method: 'DELETE' },
    accessToken,
  );
  return parseJsonResponse(response);
}

const inFlightRequests = new Map();

function deduplicatedFetch(cacheKey, fetchFn) {
  if (inFlightRequests.has(cacheKey)) {
    return inFlightRequests.get(cacheKey);
  }
  const promise = fetchFn().finally(() => {
    inFlightRequests.delete(cacheKey);
  });
  inFlightRequests.set(cacheKey, promise);
  return promise;
}

export async function profileDataset({ datasetId, domain, target, accessToken } = {}) {
  const cacheKey = `prof_${datasetId}_${domain || ''}_${target || ''}`;
  return deduplicatedFetch(cacheKey, async () => {
    const headers = { 'Content-Type': 'application/json' };
    if (accessToken) headers.Authorization = `Bearer ${accessToken}`;
    const response = await fetch(`${API_BASE_URL}/api/v1/datasets/${datasetId}/profile`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ domain, target }),
    });
    return parseJsonResponse(response);
  });
}

export async function validateDataset({ datasetId, domain, accessToken, target, timeColumn }) {
  const payload = { schema_type: `${domain}_v1`, strict_mode: true };
  if (target) payload.target = target;
  if (timeColumn) payload.time_column = timeColumn;
  const response = await fetch(`${API_BASE_URL}/api/v1/datasets/${datasetId}/validate`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${accessToken}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  });
  return parseJsonResponse(response);
}

export async function preprocessDataset({
  datasetId,
  accessToken,
  target,
  timeColumn,
  columnMapping,
  location,
  predictors,
}) {
  const body = {
    generate_lags: false,
    generate_forecast_features: true,
  };
  if (target) body.target = target;
  if (timeColumn) body.time_column = timeColumn;
  if (columnMapping) body.column_mapping = columnMapping;
  if (location) body.location = location;
  if (Array.isArray(predictors) && predictors.length > 0) body.predictors = predictors;

  const response = await fetch(`${API_BASE_URL}/api/v1/datasets/${datasetId}/preprocess`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${accessToken}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(body),
  });
  return parseJsonResponse(response);
}

export async function fetchDatasetGeography({ datasetId, geoFilters, location, accessToken } = {}) {
  const payload = { ...(geoFilters || {}) };
  if (location) payload.location = location;
  const cacheKey = `geo_${datasetId}_${JSON.stringify(payload)}`;
  return deduplicatedFetch(cacheKey, async () => {
    const headers = { 'Content-Type': 'application/json' };
    if (accessToken) headers.Authorization = `Bearer ${accessToken}`;
    const response = await fetch(`${API_BASE_URL}/api/v1/datasets/${datasetId}/geography`, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
    });
    return parseJsonResponse(response);
  });
}

function getAuthHeaders(accessToken, extraHeaders = {}) {
  const token = resolveCurrentToken(accessToken);
  const headers = { 'Content-Type': 'application/json', ...extraHeaders };
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }
  return headers;
}

export async function runForecast({
  domain,
  model,
  datasetId,
  target,
  location,
  geoFilters,
  featuresDir,
  predictionLimit = 100,
  selectionMethod,
  forceRetrain = false,
  accessToken,
}) {
  const isDemo = !datasetId || datasetId.startsWith('demo_');
  const targetFeaturesDir = featuresDir || (isDemo ? (DOMAIN_FEATURE_ARTIFACTS[domain] || DOMAIN_FEATURE_ARTIFACTS.retail) : undefined);
  const body = {
    domain,
    model,
    dataset_id: datasetId,
    dataset: datasetId,
    target,
    location,
    geo_filters: geoFilters,
    features_dir: targetFeaturesDir,
    prediction_limit: predictionLimit,
    force_retrain: forceRetrain,
  };
  if (selectionMethod) {
    body.selection_method = selectionMethod;
  }
  const response = await authenticatedFetch(
    `${API_BASE_URL}/api/v1/forecasting/forecast`,
    { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) },
    accessToken,
  );
  return parseJsonResponse(response);
}

export async function fetchLatestForecast({ datasetId, model, location, domain, accessToken }) {
  const targetDatasetId = datasetId || (domain === 'electricity' ? 'demo_electricity' : 'demo_retail');
  const params = new URLSearchParams();
  if (model && model !== 'auto_select') params.set('model', model);
  if (location) params.set('location', location);
  if (domain) params.set('domain', domain);

  const qs = params.toString() ? `?${params.toString()}` : '';
  const response = await authenticatedFetch(
    `${API_BASE_URL}/api/v1/forecasting/datasets/${encodeURIComponent(targetDatasetId)}/latest${qs}`,
    { method: 'GET' },
    accessToken,
  );
  return parseJsonResponse(response);
}

export async function fetchForecastHistory({ domain, model, limit = 20, accessToken } = {}) {
  const params = new URLSearchParams();
  if (domain) params.set('domain', domain);
  if (model) params.set('model', model);
  if (limit != null) params.set('limit', String(limit));
  const query = params.toString();
  const response = await authenticatedFetch(
    `${API_BASE_URL}/api/v1/forecasting/history${query ? `?${query}` : ''}`,
    {},
    accessToken,
  );
  return parseJsonResponse(response);
}

export async function runFutureForecast({ domain, model, datasetId, target, location, geoFilters, horizon, featuresDir, accessToken }) {
  const isDemo = !datasetId || datasetId.startsWith('demo_');
  const targetFeaturesDir = featuresDir || (isDemo ? (DOMAIN_FEATURE_ARTIFACTS[domain] || DOMAIN_FEATURE_ARTIFACTS.retail) : undefined);
  const response = await authenticatedFetch(
    `${API_BASE_URL}/api/v1/forecasting/future`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        domain,
        model,
        dataset_id: datasetId,
        dataset: datasetId,
        target,
        location,
        geo_filters: geoFilters,
        features_dir: targetFeaturesDir,
        horizon,
      }),
    },
    accessToken,
    { timeoutMs: 90000 },
  );
  return parseJsonResponse(response);
}

export async function compareModels({ domain, datasetId, target, location, geoFilters, featuresDir, selectionMetric = 'rmse', models, accessToken }) {
  const isDemo = !datasetId || datasetId.startsWith('demo_');
  const targetFeaturesDir = featuresDir || (isDemo ? (DOMAIN_FEATURE_ARTIFACTS[domain] || DOMAIN_FEATURE_ARTIFACTS.retail) : undefined);
  const body = {
    domain,
    dataset_id: datasetId,
    dataset: datasetId,
    target,
    location,
    geo_filters: geoFilters,
    features_dir: targetFeaturesDir,
    selection_metric: selectionMetric,
  };
  if (models && models.length > 0) {
    body.models = models;
  }
  const response = await authenticatedFetch(
    `${API_BASE_URL}/api/v1/forecasting/compare`,
    { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) },
    accessToken,
  );
  return parseJsonResponse(response);
}

export async function explainForecast({
  domain,
  model,
  datasetId,
  target,
  location,
  geoFilters,
  featuresDir,
  explanationType = 'global',
  method = 'shap',
  sampleIndex,
  accessToken,
}) {
  const isDemo = !datasetId || datasetId.startsWith('demo_');
  const targetFeaturesDir = featuresDir || (isDemo ? (DOMAIN_FEATURE_ARTIFACTS[domain] || DOMAIN_FEATURE_ARTIFACTS.retail) : undefined);
  const body = {
    domain,
    model,
    dataset_id: datasetId,
    dataset: datasetId,
    target,
    location,
    geo_filters: geoFilters,
    features_dir: targetFeaturesDir,
    explanation_type: explanationType,
    method,
  };
  if (sampleIndex !== undefined && sampleIndex !== null && Number.isFinite(Number(sampleIndex))) {
    body.sample_index = Number(sampleIndex);
  }
  const response = await authenticatedFetch(
    `${API_BASE_URL}/api/v1/explainability/explain`,
    { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) },
    accessToken,
    { timeoutMs: 90000 },
  );
  return parseJsonResponse(response);
}

export async function generateXaiNarrative({
  domain,
  model,
  datasetId,
  datasetName,
  datasetHash,
  target,
  method = 'shap',
  explanationType = 'global',
  viewMode = 'individual',
  sampleIndex,
  timestamp,
  prediction,
  actualValue,
  baseValue,
  intercept,
  forecastTrend,
  features,
  shapContributions,
  featureImportance,
  featureAttributions,
  metrics,
  accessToken,
}) {
  const response = await authenticatedFetch(
    `${API_BASE_URL}/api/v1/explainability/narrative`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        domain,
        model,
        dataset_id: datasetId,
        dataset_name: datasetName,
        dataset_hash: datasetHash,
        target,
        method,
        explanation_type: explanationType,
        view_mode: viewMode,
        sample_index: sampleIndex,
        timestamp,
        prediction,
        actual_value: actualValue,
        base_value: baseValue,
        intercept,
        forecast_trend: forecastTrend,
        features,
        shap_contributions: shapContributions,
        feature_importance: featureImportance,
        feature_attributions: featureAttributions,
        metrics,
      }),
    },
    accessToken,
  );
  return parseJsonResponse(response);
}

export async function fetchLlmExplanation({ domain, model, datasetId, target, location, geoFilters, featuresDir, accessToken }) {
  const isDemo = !datasetId || datasetId.startsWith('demo_');
  const targetFeaturesDir = featuresDir || (isDemo ? (DOMAIN_FEATURE_ARTIFACTS[domain] || DOMAIN_FEATURE_ARTIFACTS.retail) : undefined);
  const response = await authenticatedFetch(
    `${API_BASE_URL}/api/v1/explainability/llm-explanation`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        domain,
        model,
        dataset_id: datasetId,
        dataset: datasetId,
        target,
        location,
        geo_filters: geoFilters,
        features_dir: targetFeaturesDir,
      }),
    },
    accessToken,
  );
  return parseJsonResponse(response);
}



export async function fetchDashboardSummary({ recentLimit = 10, domain } = {}) {
  const params = new URLSearchParams();
  if (recentLimit != null) params.set('recent_limit', String(recentLimit));
  if (domain) params.set('domain', String(domain).toLowerCase().trim());
  const response = await fetch(`${API_BASE_URL}/api/v1/dashboard?${params.toString()}`);
  return parseJsonResponse(response);
}

export async function fetchModelsCatalog() {
  const response = await fetch(`${API_BASE_URL}/api/v1/dashboard/models`);
  return parseJsonResponse(response);
}

export async function fetchReports({ domain, limit = 20 } = {}) {
  const params = new URLSearchParams();
  if (domain) params.set('domain', domain);
  if (limit != null) params.set('limit', String(limit));
  const query = params.toString();
  const response = await fetch(`${API_BASE_URL}/api/v1/reports${query ? `?${query}` : ''}`);
  return parseJsonResponse(response);
}

export async function fetchReport(runId) {
  const response = await fetch(`${API_BASE_URL}/api/v1/reports/${encodeURIComponent(runId)}`);
  return parseJsonResponse(response);
}

export function getReportPdfUrl(runId) {
  return `${API_BASE_URL}/api/v1/reports/${encodeURIComponent(runId)}/pdf`;
}

export function getReportExportUrl(runId, format = 'csv') {
  return `${API_BASE_URL}/api/v1/reports/${encodeURIComponent(runId)}/export/${encodeURIComponent(format)}`;
}

export async function downloadReportPdf(runId) {
  const url = getReportPdfUrl(runId);
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to download PDF report (HTTP ${response.status})`);
  }
  const blob = await response.blob();
  const downloadUrl = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = downloadUrl;
  a.download = `SmartXSense_Report_${runId}.pdf`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.URL.revokeObjectURL(downloadUrl);
}

export async function exportReportData(runId, format = 'csv') {
  const url = getReportExportUrl(runId, format);
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to export report as ${format.toUpperCase()} (HTTP ${response.status})`);
  }
  const blob = await response.blob();
  const downloadUrl = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = downloadUrl;
  a.download = format === 'json' ? `SmartXSense_Report_${runId}.json` : `SmartXSense_Forecast_${runId}.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.URL.revokeObjectURL(downloadUrl);
}

export async function fetchSystemSettings() {
  const response = await fetch(`${API_BASE_URL}/api/v1/settings`);
  return parseJsonResponse(response);
}

export async function fetchHealthStatus() {
  const response = await fetch(`${API_BASE_URL}/api/v1/health`);
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error('Unable to reach SmartXSense health endpoint.');
  }
  if (!response.ok && !data?.data) {
    throw new Error(data?.message || `Health check failed with status ${response.status}`);
  }
  return data.data || data;
}

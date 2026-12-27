import React, { useState, useEffect, useRef, useMemo } from 'react';
import {
  TrendingUp,
  Database,
  History,
  LineChart as LineChartIcon,
  BarChart2,
  Calendar,
  Sparkles,
  Play,
  RefreshCw,
  Eye,
  Trash2,
  Download,
  ArrowRight,
  CheckCircle2,
  AlertTriangle,
  AlertCircle,
  ShoppingBag,
  Zap,
  Search,
  Filter,
  Check,
  Globe,
  Activity,
  Cpu,
  Clock,
  Info,
  FileSpreadsheet,
  FileText,
} from 'lucide-react';
import { THEME, STYLES } from '../../styles/theme';
import XaiPanel from '../xai/XaiPanel';
import {
  formatFutureModelStatus,
  sliceFutureHistoricalTail,
} from '../../utils/futureHorizonDisplay';

import {
  LineChart, Line, BarChart, Bar, Cell,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, ReferenceLine
} from 'recharts';
import {
  runForecast,
  compareModels,
  explainForecast,
  runFutureForecast,
  fetchForecastHistory,
  fetchDatasets,
  profileDataset,
  fetchDatasetGeography,
  fetchLatestForecast,
  FUTURE_HORIZON_PRESETS,
  FREQUENCY_HORIZON_PRESETS,
  formatHorizonPresetLabel,
  horizonStepLabel,
  FUTURE_SUPPORTED_MODELS,
  DOMAIN_FEATURE_ARTIFACTS,
  uploadDataset,
  getDatasetDetail,
  validateDataset,
  preprocessDataset,
  deleteDataset,
} from '../../services/mlApi';
import {
  exportFutureForecastCsv,
  exportFutureForecastJson,
  exportTestForecastCsv,
  exportTestForecastJson,
} from '../../utils/forecastExport';
import {
  isApplicabilityNaError,
  parseApplicabilityDetails,
  formatUserFacingError,
  buildUnivariateNotice,
} from '../../utils/applicabilityPresentation';
import {
  buildConfirmationTargetOptions,
  buildConfirmationTimeOptions,
  evaluateForecastReadiness,
  formatFrequencyAndChronology,
  shouldRequireMappingConfirmation,
  summarizeSemanticMappings,
} from '../../utils/datasetGovernance';

const COLORS = {
  primary: THEME.accent.primaryLight,
  secondary: '#818CF8',
  accent: THEME.semantic.danger,
  success: THEME.semantic.success,
  warning: THEME.semantic.warning,
  bg: {
    dark: THEME.bg.canvas,
    card: THEME.bg.surface,
    cardHover: THEME.bg.surfaceHover,
    border: THEME.bg.border,
  },
  text: {
    primary: THEME.text.primary,
    secondary: THEME.text.secondary,
    muted: THEME.text.muted,
  },
};

const customTooltipStyle = {
  backgroundColor: THEME.bg.surface,
  border: `1px solid ${THEME.bg.border}`,
  borderRadius: THEME.radius.md,
  color: THEME.text.primary,
  fontSize: 12,
  padding: '10px 14px',
  boxShadow: '0 8px 24px rgba(0,0,0,0.4)',
};

const formatTimestamp = (ts) => {
  if (!ts) return '';
  try {
    const d = new Date(ts);
    if (isNaN(d.getTime())) return String(ts);
    return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
  } catch (e) {
    return String(ts);
  }
};

const formatNumber = (val, decimals = 2) => {
  if (val === undefined || val === null || isNaN(val)) return '—';
  return Number(val).toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
};

const formatMape = (val) => {
  if (val === undefined || val === null || isNaN(val)) return '—';
  const num = Number(val);
  const pct = num < 50 ? num * 100 : num;
  return `${pct.toFixed(2)}%`;
};

const formatFeatureName = (name) => {
  if (!name) return '';
  const dictionary = {
    city_tier: 'City Tier',
    cpi_clothing: 'CPI Clothing',
    cpi_combined: 'CPI Combined',
    city: 'City',
    category: 'Product Category',
    temperature_c: 'Temperature (°C)',
    humidity: 'Humidity (%)',
    demand_mw: 'Demand (MW)',
    sales: 'Sales Units',
    rolling_mean_7: 'Rolling Mean (7d)',
    rolling_mean_30: 'Rolling Mean (30d)',
    lag_1: 'Lag 1',
    lag_7: 'Lag 7',
    day_of_week: 'Day of Week',
    is_weekend: 'Weekend Flag',
    holiday_flag: 'Holiday Flag',
  };
  if (dictionary[name]) return dictionary[name];

  return String(name)
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
};

const DOMAIN_CONTEXTS = {
  retail: 'Forecasting retail sales demand using historical sales, pricing, economic indicators, calendar signals, and lag features.',
  electricity: 'Forecasting electricity load demand using temporal patterns, historical load, and rolling aggregate features.',
};

/**
 * Clean markdown emphasis and backticks from heading text, preserving emojis and titles.
 */
function cleanHeadingText(text) {
  if (typeof text !== 'string') return text;
  return text
    .replace(/\*\*\*/g, '')
    .replace(/\*\*/g, '')
    .replace(/(^|\s)\*([^*]+)\*(\s|$)/g, '$1$2$3')
    .replace(/`([^`]+)`/g, '$1')
    .trim();
}

/**
 * Render inline markdown (bold, italic, code) into styled React elements.
 * Transforms **text** to visually emphasized bold text and *text* to italic,
 * preventing literal markdown asterisks from appearing in the UI while
 * preserving mathematical notation (e.g. 2 * 3).
 */
function renderInlineMarkdown(text, keyPrefix = 'inline') {
  if (typeof text !== 'string' || !text) return text;

  // Match inline markdown tokens:
  // 1. ***bold italic***
  // 2. **bold**
  // 3. *italic* (non-whitespace bounded to prevent matching arithmetic multiplication like `2 * 3`)
  // 4. `inline code`
  const tokenRegex = /(\*\*\*(?!\s)[^*]+?(?<!\s)\*\*\*|\*\*(?!\s)[^*]+?(?<!\s)\*\*|\*(?!\s)[^*]+?(?<!\s)\*|`[^`]+`)/g;

  const elements = [];
  let lastIndex = 0;
  let match;

  while ((match = tokenRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      const rawChunk = text.slice(lastIndex, match.index);
      // Clean any accidental dangling unclosed ** markers in raw text chunk
      elements.push(rawChunk.replace(/\*\*/g, ''));
    }

    const token = match[0];
    const key = `${keyPrefix}-${match.index}`;

    if (token.startsWith('***') && token.endsWith('***')) {
      elements.push(
        <strong key={key} style={{ fontWeight: 700, fontStyle: 'italic', color: COLORS.text.primary }}>
          {token.slice(3, -3)}
        </strong>
      );
    } else if (token.startsWith('**') && token.endsWith('**')) {
      elements.push(
        <strong key={key} style={{ fontWeight: 700, color: COLORS.text.primary }}>
          {token.slice(2, -2)}
        </strong>
      );
    } else if (token.startsWith('*') && token.endsWith('*')) {
      elements.push(
        <em key={key} style={{ fontStyle: 'italic' }}>
          {token.slice(1, -1)}
        </em>
      );
    } else if (token.startsWith('`') && token.endsWith('`')) {
      elements.push(
        <code
          key={key}
          style={{
            fontFamily: "'Space Mono', monospace",
            background: 'rgba(255, 255, 255, 0.08)',
            padding: '1px 5px',
            borderRadius: 4,
            fontSize: '0.9em',
          }}
        >
          {token.slice(1, -1)}
        </code>
      );
    }

    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    const trailingChunk = text.slice(lastIndex);
    elements.push(trailingChunk.replace(/\*\*/g, ''));
  }

  return elements.length > 0 ? elements : text.replace(/\*\*/g, '');
}

/**
 * Render a markdown-formatted LLM explanation (with ### headings, bullets, and inline emphasis)
 * as styled React elements. Prevents raw ### and ** characters from appearing literally in the UI.
 */
function renderMarkdownExplanation(text) {
  if (!text) return null;
  const lines = text.split('\n');
  const elements = [];
  let currentParagraphLines = [];

  const flushParagraph = (key) => {
    if (currentParagraphLines.length > 0) {
      const joined = currentParagraphLines.join(' ').trim();
      if (joined) {
        elements.push(
          <p key={`p-${key}`} style={{ margin: '0 0 6px 0', lineHeight: 1.65, color: COLORS.text.primary }}>
            {renderInlineMarkdown(joined, `p-${key}`)}
          </p>
        );
      }
      currentParagraphLines = [];
    }
  };

  lines.forEach((line, idx) => {
    const headingMatch = line.match(/^\s*#{1,4}\s+(.+)/);
    const standaloneHeadingMatch = !headingMatch && line.match(/^\s*(?:[^\w\s]+\s*)?\*\*(Situation|Why\s*(?:\/|or)?\s*Possible Causes|Recommended Actions\s*(?:\/|and|&)?\s*Remedies|Precautions|AI Forecast Summary)\*\*:?\s*$/i);
    const bulletMatch = line.match(/^\s*[-*•]\s+(.+)/);
    const numberedMatch = line.match(/^\s*(\d+\.)\s+(.+)/);

    if (headingMatch || standaloneHeadingMatch) {
      flushParagraph(idx);
      const headingRaw = headingMatch ? headingMatch[1] : standaloneHeadingMatch[0];
      const headingText = cleanHeadingText(headingRaw);
      elements.push(
        <div key={`h-${idx}`} style={{
          fontSize: 13,
          fontWeight: 800,
          color: COLORS.primary,
          marginTop: elements.length > 0 ? 14 : 0,
          marginBottom: 6,
          fontFamily: "'Space Grotesk', sans-serif",
          letterSpacing: '0.01em',
        }}>
          {headingText}
        </div>
      );
    } else if (bulletMatch) {
      flushParagraph(idx);
      elements.push(
        <div key={`b-${idx}`} style={{ display: 'flex', gap: 6, marginBottom: 4, color: COLORS.text.primary, fontSize: 14, lineHeight: 1.6 }}>
          <span style={{ color: COLORS.primary, flexShrink: 0 }}>•</span>
          <span>{renderInlineMarkdown(bulletMatch[1], `b-${idx}`)}</span>
        </div>
      );
    } else if (numberedMatch) {
      flushParagraph(idx);
      elements.push(
        <div key={`num-${idx}`} style={{ display: 'flex', gap: 6, marginBottom: 4, color: COLORS.text.primary, fontSize: 14, lineHeight: 1.6 }}>
          <span style={{ color: COLORS.primary, fontWeight: 700, flexShrink: 0, minWidth: 18 }}>{numberedMatch[1]}</span>
          <span>{renderInlineMarkdown(numberedMatch[2], `num-${idx}`)}</span>
        </div>
      );
    } else if (line.trim() === '') {
      flushParagraph(idx);
    } else {
      currentParagraphLines.push(line.trim());
    }
  });
  flushParagraph('end');
  return elements;
}


export default function ForecastDashboard({
  initialDomain = 'retail',
  initialTab = 'forecast',
  onTabChange = null,
  onDomainChange = null,
  userRole = 'viewer',
  accessToken = null,
}) {
  const [domain, setDomain] = useState(initialDomain);

  // Unified Page Architecture:
  // 1. Forecast Workspace ('workspace')
  // 2. Datasets ('datasets')
  // 3. Forecast History ('history')
  const resolveInitialTabs = (tab) => {
    if (tab === 'datasets') return { primary: 'datasets', subView: 'forecast' };
    if (tab === 'history') return { primary: 'history', subView: 'forecast' };
    if (['comparison', 'future', 'xai'].includes(tab)) return { primary: 'workspace', subView: tab };
    return { primary: 'workspace', subView: 'forecast' };
  };

  const initialResolved = resolveInitialTabs(initialTab);
  const [primaryTab, setPrimaryTab] = useState(initialResolved.primary);
  const [workspaceSubView, setWorkspaceSubView] = useState(initialResolved.subView);
  const [model, setModel] = useState('auto_select');

  // Synchronize incoming tab changes from parent router
  useEffect(() => {
    if (initialTab) {
      const { primary, subView } = resolveInitialTabs(initialTab);
      setPrimaryTab(primary);
      setWorkspaceSubView(subView);
    }
  }, [initialTab]);

  const handlePrimaryTabSwitch = (tabId) => {
    setPrimaryTab(tabId);
    if (typeof onTabChange === 'function') {
      onTabChange(tabId);
    }
    if (tabId === 'datasets' && selectedDatasetId && !previewData) {
      loadDatasetPreview(selectedDatasetId);
    }
    if (tabId === 'history') {
      loadForecastHistory();
    }
  };

  const handleWorkspaceSubViewSwitch = (subViewId) => {
    setWorkspaceSubView(subViewId);
    if (typeof onTabChange === 'function') {
      onTabChange(subViewId);
    }
  };

  const handleTabSwitch = (tabId) => {
    if (tabId === 'datasets' || tabId === 'history' || tabId === 'workspace') {
      handlePrimaryTabSwitch(tabId);
    } else {
      setPrimaryTab('workspace');
      handleWorkspaceSubViewSwitch(tabId);
    }
  };

  // Dataset Management (Registry, Live Preview, Deletion)
  const [registryDomainFilter, setRegistryDomainFilter] = useState('all');
  const [previewDatasetId, setPreviewDatasetId] = useState(null);
  const [previewData, setPreviewData] = useState(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState(null);
  const [deleteLoadingId, setDeleteLoadingId] = useState(null);
  const [deleteFeedback, setDeleteFeedback] = useState(null);

  // Forecast History (Filters, Compare, Exports)
  const [historySearch, setHistorySearch] = useState('');
  const [historyDomainFilter, setHistoryDomainFilter] = useState('all');
  const [historyTypeFilter, setHistoryTypeFilter] = useState('all');
  const [compareRunAId, setCompareRunAId] = useState('');
  const [compareRunBId, setCompareRunBId] = useState('');
  const [historyNotification, setHistoryNotification] = useState(null);

  const loadDatasetPreview = async (datasetId) => {
    if (!datasetId) return;
    setPreviewDatasetId(datasetId);
    setPreviewLoading(true);
    setPreviewError(null);
    try {
      const res = await getDatasetDetail({
        datasetId,
        accessToken,
        previewRows: 10,
      });
      setPreviewData(res);
    } catch (err) {
      console.error('Failed to load dataset preview:', err);
      setPreviewError(err.message || 'Unable to load dataset preview records.');
      setPreviewData(null);
    } finally {
      setPreviewLoading(false);
    }
  };

  const handleDeleteDataset = async (datasetId, filename) => {
    if (!window.confirm(`Are you sure you want to delete dataset "${filename || datasetId}"?\nThis action cannot be undone.`)) {
      return;
    }
    setDeleteLoadingId(datasetId);
    setDeleteFeedback(null);
    try {
      await deleteDataset({ datasetId, accessToken });
      setDeleteFeedback({ type: 'success', message: `Dataset "${filename || datasetId}" deleted successfully.` });
      const refreshed = await loadDatasets(domain);
      if (selectedDatasetId === datasetId) {
        const nextDs = refreshed[0];
        if (nextDs?.dataset_id) {
          await handleDatasetChange(nextDs.dataset_id, domain, model);
        }
      }
      delete datasetSessionCache.current[datasetId];
      if (previewDatasetId === datasetId) {
        setPreviewDatasetId(null);
        setPreviewData(null);
      }
    } catch (err) {
      console.error('Failed to delete dataset:', err);
      setDeleteFeedback({ type: 'error', message: err.message || 'Failed to delete dataset.' });
    } finally {
      setDeleteLoadingId(null);
    }
  };

  const handleSelectForWorkspace = async (datasetId, dsDomain) => {
    const dsObj = datasetsList.find((d) => d.dataset_id === datasetId);
    if (dsObj && !isDatasetAvailable(dsObj)) {
      setForecastError(
        dsObj.unavailable_reason
          || `Dataset "${dsObj.filename || datasetId}" is unavailable (file missing or outside managed upload storage). Please re-upload this file.`,
      );
      return;
    }
    if (dsDomain && dsDomain !== domain) {
      setDomain(dsDomain);
      if (typeof onDomainChange === 'function') {
        onDomainChange(dsDomain);
      }
    }
    await handleDatasetChange(datasetId, dsDomain || domain, model);
    handlePrimaryTabSwitch('workspace');
    setWorkspaceSubView('forecast');
  };

  const handleLoadHistoricalRun = (run) => {
    if (!run) return;
    if (run.domain && run.domain !== domain) {
      setDomain(run.domain);
      if (typeof onDomainChange === 'function') {
        onDomainChange(run.domain);
      }
    }
    if (run.model) {
      setModel(run.model);
    }
    handlePrimaryTabSwitch('workspace');
    if (run.forecast_type === 'future') {
      setWorkspaceSubView('future');
      if (run.horizon) setFutureHorizon(run.horizon);
    } else {
      setWorkspaceSubView('forecast');
    }
    if (selectedDatasetId) {
      handleRunForecast(
        run.model,
        run.domain || domain
      );
    }
    setHistoryNotification(`Loaded ${String(run.model || '').replace(/_/g, ' ')} run from ${new Date(run.timestamp || Date.now()).toLocaleTimeString()} into Workspace.`);
    setTimeout(() => setHistoryNotification(null), 5000);
  };

  const handleExportHistoryCsv = () => {
    if (!historyRuns || historyRuns.length === 0) return;
    const headers = ['Run ID', 'Timestamp', 'Domain', 'Model', 'Forecast Type', 'Horizon', 'Predictions', 'RMSE', 'MAPE', 'MAE'];
    const rows = historyRuns.map((r) => [
      r.run_id || '',
      r.timestamp || '',
      r.domain || '',
      r.model || '',
      r.forecast_type || 'test',
      r.horizon ?? '',
      r.prediction_count ?? '',
      r.metrics?.rmse != null ? r.metrics.rmse : '',
      r.metrics?.mape != null ? r.metrics.mape : '',
      r.metrics?.mae != null ? r.metrics.mae : '',
    ]);
    const csvContent = [headers.join(','), ...rows.map((row) => row.map((val) => `"${String(val).replace(/"/g, '""')}"`).join(','))].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `smartxsense_forecast_history_${Date.now()}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportHistoryJson = () => {
    if (!historyRuns || historyRuns.length === 0) return;
    const blob = new Blob([JSON.stringify(historyRuns, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `smartxsense_forecast_history_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportSingleRunJson = (run) => {
    const blob = new Blob([JSON.stringify(run, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `smartxsense_run_${run.run_id || 'forecast'}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // State Management
  const [forecastLoading, setForecastLoading] = useState(false);
  const [forecastStage, setForecastStage] = useState('');
  const [forecastData, setForecastData] = useState(null);
  const [forecastError, setForecastError] = useState(null);


  const [compareLoading, setCompareLoading] = useState(false);
  const [compareData, setCompareData] = useState(null);
  const [compareError, setCompareError] = useState(null);
  const autoCompareAttemptedKey = useRef(null);
  const compareInFlightRef = useRef(false);

  const isDatasetAvailable = (ds) => Boolean(ds && (ds.is_demo || ds.file_available !== false));

  const [autoSelectedModel, setAutoSelectedModel] = useState(null);
  const [autoSelectReason, setAutoSelectReason] = useState(null);
  const [modelApplicabilityNotice, setModelApplicabilityNotice] = useState(null);

  const [explainLoading, setExplainLoading] = useState(false);
  const [explainData, setExplainData] = useState(null);
  const [explainError, setExplainError] = useState(null);

  const [futureModel, setFutureModel] = useState('random_forest');
  const [futureHorizon, setFutureHorizon] = useState(
    FUTURE_HORIZON_PRESETS[initialDomain]?.[0] || 7
  );
  const [customHorizonInput, setCustomHorizonInput] = useState('');
  const [futureLoading, setFutureLoading] = useState(false);
  const [futureData, setFutureData] = useState(null);
  const [futureError, setFutureError] = useState(null);

  const [customFeaturesDir, setCustomFeaturesDir] = useState(null);
  const [uploadFile, setUploadFile] = useState(null);
  const [uploadDomain, setUploadDomain] = useState(initialDomain);
  const [uploadLoading, setUploadLoading] = useState(false);
  const [uploadError, setUploadError] = useState(null);
  const [uploadInfo, setUploadInfo] = useState(null);
  const [uploadValidation, setUploadValidation] = useState(null);
  const [uploadProcess, setUploadProcess] = useState(null);
  const [uploadTargetConfirmation, setUploadTargetConfirmation] = useState(null);
  const [selectedUploadTarget, setSelectedUploadTarget] = useState('');
  const [selectedUploadTimeCol, setSelectedUploadTimeCol] = useState('');
  const [showManualMappingEditor, setShowManualMappingEditor] = useState(false);

  // Persistent Dataset Registry State
  const [datasetsList, setDatasetsList] = useState([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState(null);
  const [datasetsLoading, setDatasetsLoading] = useState(false);
  const [datasetsError, setDatasetsError] = useState(null);

  // Dataset Intelligence Profile State
  const [datasetProfile, setDatasetProfile] = useState(null);
  const [profileLoading, setProfileLoading] = useState(false);
  const [profileError, setProfileError] = useState(null);
  const [selectedTargetOverride, setSelectedTargetOverride] = useState(null);
  const [confirmedMappings, setConfirmedMappings] = useState({});

  // Geographic Scope State
  const [geoMeta, setGeoMeta] = useState(null);
  const [geoFilters, setGeoFilters] = useState({ country: '', state: '', district: '', region: '', city: '', location: '' });
  const [selectedLocation, setSelectedLocation] = useState('');
  const [geoLoading, setGeoLoading] = useState(false);
  const [geoError, setGeoError] = useState(null);

  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyRuns, setHistoryRuns] = useState([]);
  const [historyError, setHistoryError] = useState(null);
  const [exportStatus, setExportStatus] = useState(null);
  const canManageDatasets = ['admin', 'analyst', 'data_scientist'].includes(String(userRole).toLowerCase());
  const domainRequestToken = useRef(0);
  const datasetsRequestToken = useRef(0);
  const lastValidDatasetsRef = useRef({});
  const prevInitialDomainRef = useRef(initialDomain);
  const futureInFlightRef = useRef(false);
  const datasetSessionCache = useRef({});
  const locationForecastCache = useRef({});
  const confirmedMappingsRef = useRef({});

  const activeDatasetEntry = datasetsList.find((d) => d.dataset_id === selectedDatasetId) || null;
  const forecastReadiness = evaluateForecastReadiness({
    activeDataset: activeDatasetEntry,
    selectedDatasetId,
    datasetProfile,
    uploadValidation,
    uploadTargetConfirmation,
    selectedTargetOverride,
    confirmedMappings,
  });

  const recordConfirmedMapping = (datasetId, mapping = {}) => {
    if (!datasetId) return;
    const prev = confirmedMappingsRef.current[datasetId] || {};
    const next = {
      target: mapping.target !== undefined ? mapping.target : prev.target,
      timeColumn: mapping.timeColumn !== undefined ? mapping.timeColumn : prev.timeColumn,
    };
    confirmedMappingsRef.current = { ...confirmedMappingsRef.current, [datasetId]: next };
    setConfirmedMappings(confirmedMappingsRef.current);
    if (next.target && datasetId === selectedDatasetId) {
      setSelectedTargetOverride(next.target);
    }
  };

  const loadDatasets = async (targetDomain = domain, autoSelectId = null) => {
    const reqToken = ++datasetsRequestToken.current;
    const isStale = () => reqToken !== datasetsRequestToken.current;
    setDatasetsLoading(true);
    setDatasetsError(null);
    try {
      const res = await fetchDatasets({ domain: targetDomain, accessToken });
      if (isStale()) return null;
      const list = Array.isArray(res?.datasets) ? res.datasets : [];
      if (list.length > 0) {
        lastValidDatasetsRef.current[targetDomain] = list;
      }
      setDatasetsList(list);

      let nextSelectedId = autoSelectId;
      if (!nextSelectedId && selectedDatasetId && list.some((d) => d.dataset_id === selectedDatasetId)) {
        nextSelectedId = selectedDatasetId;
      }
      if (!nextSelectedId && list.length > 0) {
        nextSelectedId = list[0].dataset_id;
      }
      setSelectedDatasetId(nextSelectedId || null);
      if (nextSelectedId) {
        loadDatasetProfile(nextSelectedId, targetDomain);
        loadDatasetGeography(nextSelectedId, { country: '', state: '', district: '', region: '', city: '', location: '' });
      }
      return list;
    } catch (err) {
      if (isStale()) return null;
      console.error('Failed to load dataset registry:', err);
      setDatasetsError(err.message || 'Unable to load dataset registry.');
      // Preserve previously loaded valid datasets for this domain instead of wiping to 0 on temporary failure.
      const fallbackValid = lastValidDatasetsRef.current[targetDomain];
      if (Array.isArray(fallbackValid) && fallbackValid.length > 0) {
        setDatasetsList(fallbackValid);
        return fallbackValid;
      }
      return [];
    } finally {
      if (!isStale()) {
        setDatasetsLoading(false);
      }
    }
  };

  const loadDatasetProfile = async (dsId = selectedDatasetId, targetDomain = domain, targetOverride = null) => {
    if (!dsId) {
      setDatasetProfile(null);
      return;
    }
    const persistedTarget = targetOverride || confirmedMappingsRef.current[dsId]?.target || null;
    setProfileLoading(true);
    setProfileError(null);
    try {
      const res = await profileDataset({
        datasetId: dsId,
        domain: targetDomain,
        target: persistedTarget,
        accessToken,
      });
      setDatasetProfile(res);
      if (persistedTarget) {
        setSelectedTargetOverride(persistedTarget);
      } else if (res?.selected_target) {
        setSelectedTargetOverride(res.selected_target);
      }
    } catch (err) {
      console.error('Dataset profile error:', err);
      setProfileError(err.message || 'Unable to profile dataset schema.');
      setDatasetProfile(null);
    } finally {
      setProfileLoading(false);
    }
  };

  const loadDatasetGeography = async (dsId = selectedDatasetId, filters = geoFilters, loc = selectedLocation) => {
    if (!dsId) {
      setGeoMeta(null);
      return;
    }
    setGeoLoading(true);
    setGeoError(null);
    try {
      const activeLoc = loc !== undefined ? loc : selectedLocation;
      const res = await fetchDatasetGeography({
        datasetId: dsId,
        geoFilters: filters,
        location: activeLoc || undefined,
        accessToken,
      });
      setGeoMeta(res);
      return res;
    } catch (err) {
      console.error('Dataset geography error:', err);
      setGeoError(err.message || 'Unable to fetch geographic metadata.');
      setGeoMeta(null);
    } finally {
      setGeoLoading(false);
    }
  };


  const getActiveFeaturesDir = (override, activeDsId = selectedDatasetId) => {
    if (override !== undefined) return override;
    const dsObj = datasetsList.find((d) => d.dataset_id === activeDsId);
    if (dsObj && dsObj.features_dir) {
      return dsObj.features_dir;
    }
    return undefined;
  };

  const handleExport = (kind, format) => {
    setExportStatus(null);
    try {
      let filename;
      if (kind === 'test') {
        if (!forecastData) throw new Error('Run a forecast before exporting.');
        filename = format === 'csv'
          ? exportTestForecastCsv(forecastData)
          : exportTestForecastJson(forecastData);
      } else {
        if (!futureData) throw new Error('Run a future forecast before exporting.');
        filename = format === 'csv'
          ? exportFutureForecastCsv(futureData)
          : exportFutureForecastJson(futureData);
      }
      setExportStatus(`Downloaded ${filename}`);
    } catch (err) {
      console.error('Export error:', err);
      setExportStatus(err.message || 'Export failed.');
    }
  };

  const loadForecastHistory = async () => {
    setHistoryLoading(true);
    setHistoryError(null);
    try {
      const res = await fetchForecastHistory({ limit: 20 });
      setHistoryRuns(Array.isArray(res?.runs) ? res.runs : []);
    } catch (err) {
      console.error('History load error:', err);
      setHistoryError(err.message || 'Unable to load forecast history.');
      setHistoryRuns([]);
    } finally {
      setHistoryLoading(false);
    }
  };

  // Sync state only when initialDomain prop actually changes (avoid duplicate mount fetch racing init)
  useEffect(() => {
    if (prevInitialDomainRef.current === initialDomain) return;
    prevInitialDomainRef.current = initialDomain;
    handleDomainSwitch(initialDomain);
  }, [initialDomain]);

  // Initial forecast on mount: loads datasets once and triggers handleDatasetChange for default dataset
  useEffect(() => {
    let cancelled = false;
    const init = async () => {
      const list = await loadDatasets(initialDomain);
      if (cancelled || !Array.isArray(list)) return;
      const defaultDs = list.find(isDatasetAvailable) || list[0];
      if (defaultDs?.dataset_id) {
        await handleDatasetChange(defaultDs.dataset_id, initialDomain, 'auto_select');
      }
      if (!cancelled) loadForecastHistory();
    };
    init();
    return () => { cancelled = true; };
  }, []);

  // Clear stale state when domain changes
  const handleDomainSwitch = async (newDomain) => {
    if (!['retail', 'electricity'].includes(newDomain)) return;
    domainRequestToken.current += 1;
    autoCompareAttemptedKey.current = null;
    compareInFlightRef.current = false;
    setDomain(newDomain);
    setSelectedDatasetId(null);
    setDatasetsList(lastValidDatasetsRef.current[newDomain] || []);
    setModel('auto_select');
    setUploadDomain(newDomain);
    setGeoFilters({ country: '', state: '', district: '', region: '', city: '', location: '' });
    setSelectedLocation('');
    setForecastData(null);
    setCompareData(null);
    setExplainData(null);
    setAutoSelectedModel(null);
    setForecastError(null);
    setCompareError(null);
    setExplainError(null);
    setFutureData(null);
    setFutureError(null);
    setFutureModel('random_forest');
    setFutureHorizon(FUTURE_HORIZON_PRESETS[newDomain]?.[0] || 7);
    setCustomFeaturesDir(null);
    setSelectedTargetOverride(null);

    if (typeof onDomainChange === 'function') {
      onDomainChange(newDomain);
    }

    const list = await loadDatasets(newDomain);
    if (!Array.isArray(list)) return;
    const defaultDs = list.find(isDatasetAvailable) || list[0];
    if (defaultDs?.dataset_id) {
      await handleDatasetChange(defaultDs.dataset_id, newDomain, 'auto_select');
    }
  };

  // Unified dynamic dataset change handler
  const handleDatasetChange = async (selectedId, newDomain = undefined, modelOverride = undefined) => {
    const targetDomain = newDomain || domain;
    const targetModel = modelOverride || 'auto_select';
    if (!selectedId) return;
    autoCompareAttemptedKey.current = null;
    const dsEntry = datasetsList.find((d) => d.dataset_id === selectedId);
    if (dsEntry && !isDatasetAvailable(dsEntry)) {
      domainRequestToken.current += 1;
      setSelectedDatasetId(selectedId);
      setForecastData(null);
      setCompareData(null);
      setExplainData(null);
      setFutureData(null);
      setForecastLoading(false);
      setForecastError(
        dsEntry.unavailable_reason
          || `Dataset "${dsEntry.filename || selectedId}" is unavailable (file missing or outside managed upload storage). Please re-upload this file.`,
      );
      return;
    }
    domainRequestToken.current += 1;
    const requestToken = domainRequestToken.current;

    // Check client session cache first for instantaneous restoration (0 ms transition)
    const cachedSession = datasetSessionCache.current[selectedId];
    if (cachedSession && cachedSession.forecastData) {
      setSelectedDatasetId(selectedId);
      setModel(modelOverride || cachedSession.model || targetModel);
      setCustomFeaturesDir(null);
      setSelectedTargetOverride(confirmedMappingsRef.current[selectedId]?.target || null);
      setGeoMeta(cachedSession.geoMeta);
      setForecastData(cachedSession.forecastData);
      setCompareData(cachedSession.compareData);
      setExplainData(cachedSession.explainData);
      setFutureData(cachedSession.futureData || null);
      setAutoSelectedModel(cachedSession.autoSelectedModel);
      setAutoSelectReason(cachedSession.autoSelectReason);
      setGeoFilters(cachedSession.geoFilters || { country: '', state: '', district: '', region: '', city: '', location: '' });
      setSelectedLocation(cachedSession.selectedLocation || '');
      setForecastError(null);
      setCompareError(null);
      setExplainError(null);
      setFutureError(null);
      setForecastLoading(false);
      loadDatasetProfile(selectedId, targetDomain);
      return;
    }

    // Step 1: Wipe all old state and graph immediately
    setSelectedDatasetId(selectedId);
    setModel(targetModel);
    setCustomFeaturesDir(null);
    setSelectedTargetOverride(confirmedMappingsRef.current[selectedId]?.target || null);
    setGeoMeta(null);
    setForecastData(null);
    setCompareData(null);
    setExplainData(null);
    setFutureData(null);
    setAutoSelectedModel(null);
    setAutoSelectReason(null);
    setModelApplicabilityNotice(null);
    setForecastError(null);
    setCompareError(null);
    setExplainError(null);
    setFutureError(null);
    setGeoFilters({ country: '', state: '', district: '', region: '', city: '', location: '' });
    setSelectedLocation('');
    setForecastLoading(true);

    // Step 2: Load profile for new dataset
    loadDatasetProfile(selectedId, targetDomain);

    try {
      // Parallelize geography metadata retrieval and initial dataset-level latest forecast check
      const [geoRes, initialLatestRes] = await Promise.all([
        fetchDatasetGeography({
          datasetId: selectedId,
          geoFilters: {},
          accessToken,
        }),
        fetchLatestForecast({
          datasetId: selectedId,
          domain: targetDomain,
          accessToken,
        }).catch(() => null),
      ]);
      if (requestToken !== domainRequestToken.current) return;
      setGeoMeta(geoRes);

      let targetLoc = '';
      let targetFilters = { country: '', state: '', district: '', region: '', city: '', location: '' };

      if (geoRes?.has_geography && geoRes?.available_locations?.length > 0) {
        if (geoRes?.dataset_format === 'wide_multiseries') {
          setSelectedLocation('');
          setGeoFilters(targetFilters);
        } else {
          targetLoc = geoRes.available_locations[0];
          targetFilters = { ...targetFilters, location: targetLoc };
          setSelectedLocation(targetLoc);
          setGeoFilters(targetFilters);
        }
      } else {
        setSelectedLocation('');
        setGeoFilters(targetFilters);
      }

      // Check if targetLoc needs a specific latest forecast check
      let latestRes = initialLatestRes;
      if (targetLoc && (!latestRes || !latestRes.has_forecast || latestRes.forecast?.location !== targetLoc)) {
        try {
          latestRes = await fetchLatestForecast({
            datasetId: selectedId,
            location: targetLoc,
            domain: targetDomain,
            accessToken,
          });
          if (requestToken !== domainRequestToken.current) return;
        } catch (locErr) {
          console.debug('Target location forecast check bypassed:', locErr);
        }
      }

      if (latestRes && latestRes.has_forecast && latestRes.forecast) {
        const cachedForecast = latestRes.forecast;
        setForecastData(cachedForecast);
        const resolvedModel = cachedForecast.model || targetModel;
        setModel(resolvedModel);

        let recModel = null;
        if (cachedForecast.validation_benchmark) {
          setCompareData(cachedForecast.validation_benchmark);
          const benchRec = cachedForecast.validation_benchmark.recommended_model || null;
          const wasAutoSelected =
            cachedForecast.selection_method === 'validation_rmse' ||
            cachedForecast.auto_selected === true ||
            (Boolean(benchRec) &&
              String(cachedForecast.model || '').toLowerCase() === String(benchRec).toLowerCase() &&
              /auto|validation|recommended/i.test(String(cachedForecast.selection_reason || '')));
          if (wasAutoSelected) {
            recModel = benchRec;
            setAutoSelectedModel(benchRec);
          } else {
            setAutoSelectedModel(null);
          }
        } else {
          setAutoSelectedModel(null);
        }

        let expData = null;
        if (latestRes.explanation) {
          expData = latestRes.explanation;
          setExplainData(expData);
        } else if (cachedForecast.feature_importances && Object.keys(cachedForecast.feature_importances).length > 0) {
          expData = {
            model: cachedForecast.model,
            domain: targetDomain,
            method: 'native',
            feature_importance: cachedForecast.feature_importances,
            dataset_context: cachedForecast.dataset_context,
            natural_language_explanation: 'Model-native feature importances retrieved from storage.',
            is_native: true,
          };
          setExplainData(expData);
        }

        // Cache session for instant subsequent switching
        datasetSessionCache.current[selectedId] = {
          model: resolvedModel,
          geoMeta: geoRes,
          forecastData: cachedForecast,
          compareData: cachedForecast.validation_benchmark || null,
          explainData: expData,
          futureData: null,
          autoSelectedModel: recModel,
          autoSelectReason: null,
          geoFilters: targetFilters,
          selectedLocation: targetLoc,
        };

        loadForecastHistory();
        setForecastLoading(false);
        return; // Fast path successful — bypasses /compare, /forecast, and /explain!
      }

      // Fallback: If no cached forecast in storage, execute normal forecasting pipeline
      if (geoRes?.has_geography && geoRes?.available_locations?.length > 0) {
        if (geoRes?.dataset_format === 'wide_multiseries') {
          handleRunForecast(targetModel, targetDomain, undefined, false, targetFilters, '', geoRes, selectedId);
        } else {
          handleRunForecast(targetModel, targetDomain, undefined, false, targetFilters, targetLoc, geoRes, selectedId);
        }
      } else {
        handleRunForecast(targetModel, targetDomain, undefined, false, targetFilters, '', geoRes, selectedId);
      }
    } catch (err) {
      console.error('Failed to resolve geography on dataset change:', err);
      if (requestToken !== domainRequestToken.current) return;
      setSelectedLocation('');
      handleRunForecast(targetModel, targetDomain, undefined, false, {}, '', null, selectedId);
    }
  };

  // Location switch runner: immediately clears old location forecast and preserves manual model selection
  const handleLocationChange = async (nextFilters, locLabel = '') => {
    domainRequestToken.current += 1;
    const requestToken = domainRequestToken.current;
    setGeoFilters(nextFilters);
    setSelectedLocation(locLabel);

    const isManualModel = Boolean(model && model !== 'auto_select');
    const isRetailUnivariate = domain === 'retail' && isManualModel && ['arima', 'sarima'].includes(String(model).toLowerCase());

    // Retail + ARIMA/SARIMA + All Geographic Locations: never auto-run or change model
    if (isRetailUnivariate && !locLabel) {
      setForecastData(null);
      setCompareData(null);
      setExplainData(null);
      setFutureData(null);
      setForecastError(null);
      setAutoSelectedModel(null);
      setAutoSelectReason(null);
      setModelApplicabilityNotice(buildUnivariateNotice({ kind: 'all_locations', model }));
      setForecastLoading(false);
      return;
    }

    const cacheKey = `${selectedDatasetId}_${locLabel || '__all__'}_${model}`;
    const cachedLoc = locationForecastCache.current[cacheKey];
    const cacheModelMatches =
      cachedLoc &&
      (!isManualModel || String(cachedLoc.model || '').toLowerCase() === String(model).toLowerCase());
    if (cacheModelMatches && cachedLoc.forecastData) {
      setForecastData(cachedLoc.forecastData);
      setCompareData(cachedLoc.compareData || null);
      setExplainData(cachedLoc.explainData || null);
      setFutureData(cachedLoc.futureData || null);
      setAutoSelectedModel(isManualModel ? null : cachedLoc.autoSelectedModel);
      setAutoSelectReason(isManualModel ? null : (cachedLoc.autoSelectReason || null));
      setModelApplicabilityNotice(
        isRetailUnivariate
          ? buildUnivariateNotice({
              kind: 'available',
              model,
              selectedCity: locLabel,
              availableObs: cachedLoc.forecastData?.training_rows ?? null,
            })
          : null
      );
      if (!isManualModel && cachedLoc.model) {
        setModel(cachedLoc.model);
      }
      setForecastError(null);
      setForecastLoading(false);
      return;
    }

    setForecastData(null);
    setCompareData(null);
    setExplainData(null);
    setFutureData(null);
    setForecastError(null);
    setAutoSelectedModel(null);
    setAutoSelectReason(null);
    setModelApplicabilityNotice(
      isRetailUnivariate
        ? buildUnivariateNotice({ kind: 'checking', model, selectedCity: locLabel })
        : null
    );
    setForecastLoading(true);

    // Fast-path: check if location forecast exists in storage for the CURRENT model (when manual)
    try {
      const latestRes = await fetchLatestForecast({
        datasetId: selectedDatasetId,
        model: isManualModel ? model : undefined,
        location: locLabel || undefined,
        domain,
        accessToken,
      });

      if (requestToken !== domainRequestToken.current) return;

      const cachedForecast = latestRes?.forecast;
      const latestModelMatches =
        cachedForecast &&
        (!isManualModel || String(cachedForecast.model || '').toLowerCase() === String(model).toLowerCase());

      if (latestRes && latestRes.has_forecast && latestModelMatches) {
        setForecastData(cachedForecast);
        const resolvedModel = isManualModel ? model : (cachedForecast.model || model);
        if (!isManualModel) {
          setModel(resolvedModel);
        }

        let recModel = null;
        if (cachedForecast.validation_benchmark) {
          setCompareData(cachedForecast.validation_benchmark);
          const benchRec = cachedForecast.validation_benchmark.recommended_model || null;
          const wasAutoSelected =
            !isManualModel && (
              cachedForecast.selection_method === 'validation_rmse' ||
              cachedForecast.auto_selected === true ||
              (Boolean(benchRec) &&
                String(cachedForecast.model || '').toLowerCase() === String(benchRec).toLowerCase() &&
                /auto|validation|recommended/i.test(String(cachedForecast.selection_reason || '')))
            );
          if (wasAutoSelected) {
            recModel = benchRec;
            setAutoSelectedModel(benchRec);
          } else {
            setAutoSelectedModel(null);
          }
        } else {
          setAutoSelectedModel(null);
        }

        let expData = null;
        if (latestRes.explanation) {
          expData = latestRes.explanation;
          setExplainData(expData);
        } else if (cachedForecast.feature_importances && Object.keys(cachedForecast.feature_importances).length > 0) {
          expData = {
            model: cachedForecast.model,
            domain,
            method: 'native',
            feature_importance: cachedForecast.feature_importances,
            dataset_context: cachedForecast.dataset_context,
            natural_language_explanation: 'Model-native feature importances retrieved from storage.',
            is_native: true,
          };
          setExplainData(expData);
        }

        if (isRetailUnivariate) {
          setModelApplicabilityNotice(
            buildUnivariateNotice({
              kind: 'available',
              model,
              selectedCity: locLabel,
              availableObs: cachedForecast?.training_rows ?? null,
            })
          );
        }

        locationForecastCache.current[cacheKey] = {
          model: cachedForecast.model || resolvedModel,
          forecastData: cachedForecast,
          compareData: cachedForecast.validation_benchmark || null,
          explainData: expData,
          futureData: null,
          autoSelectedModel: recModel,
        };

        loadForecastHistory();
        setForecastLoading(false);
        return;
      }
    } catch (locErr) {
      if (requestToken !== domainRequestToken.current) return;
    }

    if (requestToken !== domainRequestToken.current) return;
    handleRunForecast(model, domain, undefined, false, nextFilters, locLabel, geoMeta, selectedDatasetId);
  };


  // Primary forecast runner
  const handleRunForecast = async (
    targetModel = model,
    targetDomain = domain,
    featuresDirOverride = undefined,
    forceRetrain = false,
    overrideGeoFilters = undefined,
    overrideLocation = undefined,
    overrideGeoMeta = undefined,
    overrideDatasetId = undefined,
  ) => {
    const requestToken = domainRequestToken.current;
    const activeDatasetId = overrideDatasetId !== undefined ? overrideDatasetId : selectedDatasetId;
    const activeGeo = overrideGeoFilters !== undefined ? overrideGeoFilters : geoFilters;
    const activeLoc = overrideLocation !== undefined ? overrideLocation : selectedLocation;
    const activeGeoMeta = overrideGeoMeta !== undefined ? overrideGeoMeta : geoMeta;
    const targetDsEntry = datasetsList.find((d) => d.dataset_id === activeDatasetId) || null;
    const readiness = evaluateForecastReadiness({
      activeDataset: targetDsEntry,
      selectedDatasetId: activeDatasetId,
      datasetProfile: datasetProfile && (!datasetProfile.dataset_id || datasetProfile.dataset_id === activeDatasetId) ? datasetProfile : null,
      uploadValidation,
      uploadTargetConfirmation,
      selectedTargetOverride,
      confirmedMappings: confirmedMappingsRef.current,
    });
    if (!readiness.canForecast) {
      setForecastError(readiness.blockingReason || 'Dataset is not ready for forecasting.');
      return;
    }
    const effectiveTarget = confirmedMappingsRef.current[activeDatasetId]?.target || selectedTargetOverride;

    if (primaryTab === 'datasets' || primaryTab === 'history') {
      handlePrimaryTabSwitch('workspace');
      setWorkspaceSubView('forecast');
    }

    setForecastLoading(true);
    setForecastError(null);
    setExplainData(null);
    setExplainError(null);
    setForecastData(null); // Clear previous graph immediately
    setAutoSelectedModel(null);
    setAutoSelectReason(null);
    const isUnivariateModel = ['arima', 'sarima'].includes(String(targetModel || '').toLowerCase());
    const hasLocationDropdown = Boolean(activeGeoMeta?.has_geography && activeGeoMeta?.available_locations?.length > 0);
    if (targetDomain === 'retail' && isUnivariateModel && hasLocationDropdown && !activeLoc) {
      setModelApplicabilityNotice(buildUnivariateNotice({ kind: 'all_locations', model: targetModel }));
      setForecastLoading(false);
      return;
    }
    if (targetDomain === 'retail' && String(targetModel || '').toLowerCase() === 'trend_xgboost') {
      console.warn("Trend XGBoost applicability blocked: [NO_HOURLY_LAG_STRUCTURE] Retail domain does not provide canonical hourly lag features (lag_24, lag_168).");
      setModelApplicabilityNotice(buildUnivariateNotice({
        kind: 'no_hourly_lag_structure',
        model: 'trend_xgboost',
        selectedCity: activeLoc,
        rawReason: "[NO_HOURLY_LAG_STRUCTURE] Trend XGBoost requires canonical hourly lag features (lag_24, lag_168) and continuous hourly resolution for piecewise trend detrending.",
      }));
      setForecastLoading(false);
      return;
    }
    if (targetDomain === 'retail' && isUnivariateModel && activeLoc) {
      setModelApplicabilityNotice(buildUnivariateNotice({ kind: 'checking', model: targetModel, selectedCity: activeLoc }));
    } else {
      setModelApplicabilityNotice(null);
    }

    let actualModel = targetModel;
    let recModel = null;
    let compResult = null;
    const activeFeaturesDir = getActiveFeaturesDir(featuresDirOverride);

    try {
      // Auto Select workflow
      if (targetModel === 'auto_select') {
        setCompareLoading(true);
        try {
          compResult = await compareModels({
            domain: targetDomain,
            datasetId: activeDatasetId,
            target: effectiveTarget,
            location: activeLoc || undefined,
            geoFilters: activeGeo,
            featuresDir: activeFeaturesDir,
          });
          if (requestToken !== domainRequestToken.current) return;
          setCompareData(compResult);
          actualModel = compResult.recommended_model;
          if (!actualModel) {
            throw new Error('No eligible models available for comparison on this dataset.');
          }
          recModel = actualModel;
          setAutoSelectedModel(recModel);
        } catch (err) {
          console.error('Auto-select comparison failed:', err);
          if (requestToken !== domainRequestToken.current) return;
          if (isApplicabilityNaError(err.message)) {
            const details = parseApplicabilityDetails(err.message, err.data || activeGeoMeta);
            setAutoSelectedModel('n/a');
            setAutoSelectReason(details);
            setForecastError(null);
            return;
          }
          setAutoSelectedModel(null);
          setAutoSelectReason(null);
          setForecastError(err.message || 'Auto Select comparison failed. Please verify backend service.');
          return;
        } finally {
          setCompareLoading(false);
        }
      } else {
        setAutoSelectedModel(null);
        setAutoSelectReason(null);
      }

      // Execute forecast call
      const res = await runForecast({
        domain: targetDomain,
        model: actualModel,
        datasetId: activeDatasetId,
        target: effectiveTarget,
        location: activeLoc || undefined,
        geoFilters: activeGeo,
        featuresDir: activeFeaturesDir,
        predictionLimit: 100,
        selectionMethod: targetModel === 'auto_select' ? 'validation_rmse' : undefined,
        forceRetrain,
      });

      if (requestToken !== domainRequestToken.current) return;
      setForecastData(res);
      if (targetDomain === 'retail' && isUnivariateModel) {
        setModelApplicabilityNotice(buildUnivariateNotice({
          kind: 'available',
          model: actualModel,
          selectedCity: activeLoc,
          availableObs: res?.training_rows ?? null,
        }));
      }
      loadForecastHistory();

      if (activeDatasetId) {
        datasetSessionCache.current[activeDatasetId] = {
          model: actualModel,
          geoMeta: activeGeoMeta,
          forecastData: res,
          compareData: compResult || null,
          explainData: null,
          futureData: null,
          autoSelectedModel: actualModel,
          geoFilters: activeGeo,
          selectedLocation: activeLoc,
        };
        const locKey = `${activeDatasetId}_${activeLoc || '__all__'}_${targetModel}`;
        locationForecastCache.current[locKey] = {
          model: actualModel,
          forecastData: res,
          compareData: compResult || null,
          explainData: null,
          futureData: null,
          autoSelectedModel: targetModel === 'auto_select' ? actualModel : null,
        };
      }

      // Trigger SHAP explainability for all supported tree/hybrid models
      if (['random_forest', 'xgboost', 'trend_xgboost', 'hybrid'].includes(actualModel)) {
        if (targetDomain === 'electricity') {
          // For Electricity, display available model-native feature importances immediately
          // without waiting for the expensive detailed SHAP TreeExplainer calculation.
          // Detailed SHAP remains available on-demand via the explicit button below.
          if (res?.feature_importances && Object.keys(res.feature_importances).length > 0) {
            setExplainData({
              model: actualModel,
              domain: targetDomain,
              method: 'native',
              feature_importance: res.feature_importances,
              dataset_context: res.dataset_context,
              natural_language_explanation: 'Model-native feature importances (Gini/gain importance) computed during training. Detailed SHAP TreeExplainer values can be computed on demand below.',
              is_native: true,
            });
          }
        } else {
          // Retail and other domains retain existing automatic SHAP calculation unchanged
          fetchExplainability(targetDomain, actualModel, activeFeaturesDir, activeGeo, activeLoc, activeDatasetId);
        }
      }
    } catch (err) {
      console.error('Forecast error:', err);
      if (requestToken !== domainRequestToken.current) return;
      if (isApplicabilityNaError(err.message)) {
        const parsed = parseApplicabilityDetails(err.message, err.data || activeGeoMeta, activeLoc);
        if (parsed && parsed.reasonCode === 'NO_HOURLY_LAG_STRUCTURE') {
          setModelApplicabilityNotice(buildUnivariateNotice({
            kind: 'no_hourly_lag_structure',
            model: actualModel,
            selectedCity: activeLoc,
            availableObs: parsed.trainObservations,
            rawReason: err.message,
          }));
          setForecastError(null);
        } else if (['arima', 'sarima'].includes(String(actualModel || '').toLowerCase()) && parsed) {
          if (parsed.reasonCode === 'INTERLEAVED_PANEL') {
            setModelApplicabilityNotice(buildUnivariateNotice({
              kind: 'interleaved',
              model: actualModel,
              selectedCity: activeLoc,
              availableObs: parsed.trainObservations,
            }));
            setForecastError(null);
          } else if (parsed.reasonCode === 'INSUFFICIENT_HISTORY' || parsed.reasonCode === 'INSUFFICIENT_SEASONAL_HISTORY') {
            setModelApplicabilityNotice(buildUnivariateNotice({
              kind: 'insufficient',
              model: actualModel,
              selectedCity: activeLoc,
              availableObs: parsed.trainObservations,
              requiredObs: parsed.minimumRequired,
            }));
            setForecastError(null);
          } else {
            setForecastError(formatUserFacingError(err.message, err.data || activeGeoMeta, activeLoc));
          }
        } else {
          setForecastError(formatUserFacingError(err.message, err.data || activeGeoMeta, activeLoc));
        }
      } else {
        setForecastError(err.message || 'Forecast request failed. Please verify backend service.');
      }
    } finally {
      setForecastLoading(false);
    }
  };

  // Model comparison runner
  const handleCompareModels = async (force = false) => {
    if (!force && compareInFlightRef.current) return;
    if (!selectedDatasetId) return;
    const activeDs = datasetsList.find((d) => d.dataset_id === selectedDatasetId);
    if (activeDs && activeDs.domain && activeDs.domain.toLowerCase() !== domain.toLowerCase()) {
      return;
    }
    if (activeDs && !isDatasetAvailable(activeDs)) {
      setCompareError(
        activeDs.unavailable_reason
          || `Dataset "${activeDs.filename || selectedDatasetId}" is unavailable. Please re-upload this file.`,
      );
      return;
    }
    if (force) {
      autoCompareAttemptedKey.current = `${domain}::${selectedDatasetId || ''}::${selectedLocation || '__all__'}::${selectedTargetOverride || ''}`;
      setCompareData(null);
    }
    handleTabSwitch('comparison');
    const requestToken = domainRequestToken.current;
    compareInFlightRef.current = true;
    setCompareLoading(true);
    setCompareError(null);
    try {
      const res = await compareModels({
        domain,
        datasetId: selectedDatasetId,
        target: selectedTargetOverride,
        location: selectedLocation || undefined,
        geoFilters,
        featuresDir: getActiveFeaturesDir(),
      });
      if (requestToken === domainRequestToken.current) {
        setCompareData(res);
        if (selectedDatasetId && datasetSessionCache.current[selectedDatasetId]) {
          datasetSessionCache.current[selectedDatasetId] = {
            ...datasetSessionCache.current[selectedDatasetId],
            compareData: res,
          };
        }
      }
    } catch (err) {
      console.error('Comparison error:', err);
      if (isApplicabilityNaError(err.message)) {
        setCompareError(formatUserFacingError(err.message, err.data || geoMeta, selectedLocation));
      } else {
        setCompareError(err.message || 'Model comparison request failed. Please verify backend service.');
      }
    } finally {
      compareInFlightRef.current = false;
      setCompareLoading(false);
    }
  };

  // Automatically fetch the full multi-model comparison when opening Model Comparison
  // if only 0 or 1 candidate model is currently populated (e.g. after a single-model run).
  useEffect(() => {
    if (primaryTab !== 'workspace' || workspaceSubView !== 'comparison') return;
    if (!selectedDatasetId || datasetsLoading || compareLoading || forecastLoading || compareInFlightRef.current) return;
    const activeDs = datasetsList.find((d) => d.dataset_id === selectedDatasetId);
    if (!activeDs) return;
    if (activeDs.domain && activeDs.domain.toLowerCase() !== domain.toLowerCase()) return;
    if (!isDatasetAvailable(activeDs)) return;

    const rankingCount = Array.isArray(compareData?.ranking) ? compareData.ranking.length : 0;
    if (rankingCount >= 2) return;

    const attemptKey = `${domain}::${selectedDatasetId}::${selectedLocation || '__all__'}::${selectedTargetOverride || ''}`;
    if (autoCompareAttemptedKey.current === attemptKey) return;

    autoCompareAttemptedKey.current = attemptKey;
    handleCompareModels(false);
  }, [
    primaryTab,
    workspaceSubView,
    selectedDatasetId,
    domain,
    datasetsLoading,
    selectedLocation,
    selectedTargetOverride,
    compareData,
    compareLoading,
    forecastLoading,
    datasetsList,
  ]);

  // Explainability runner
  const fetchExplainability = async (
    expDomain,
    expModel,
    featuresDirOverride = undefined,
    expGeo = geoFilters,
    expLoc = selectedLocation,
    expDatasetId = undefined,
  ) => {
    const requestToken = domainRequestToken.current;
    setExplainLoading(true);
    setExplainError(null);
    try {
      const res = await explainForecast({
        domain: expDomain,
        model: expModel,
        datasetId: expDatasetId || selectedDatasetId,
        target: selectedTargetOverride,
        location: expLoc || undefined,
        geoFilters: expGeo,
        featuresDir: getActiveFeaturesDir(featuresDirOverride),
        explanationType: 'global',
        method: 'shap',
      });
      if (requestToken === domainRequestToken.current) setExplainData(res);
    } catch (err) {
      console.error('Explainability error:', err);
      setExplainError('Explainability request failed for this model.');
    } finally {
      setExplainLoading(false);
    }
  };

  const futureSupportedModels = FUTURE_SUPPORTED_MODELS[domain] || [];
  const isFutureModelSupported = futureSupportedModels.includes(futureModel);

  const handleRunFutureForecast = async () => {
    if (futureInFlightRef.current) return;
    const requestToken = domainRequestToken.current;
    if (!forecastReadiness.canForecast) {
      setFutureError(forecastReadiness.blockingReason || 'Dataset is not ready for forecasting.');
      return;
    }
    if (!isFutureModelSupported) {
      setFutureError(`Future forecasting is not currently supported for model ${futureModel}.`);
      return;
    }
    const effectiveTarget = confirmedMappingsRef.current[selectedDatasetId]?.target || selectedTargetOverride;
    futureInFlightRef.current = true;
    setFutureData(null);
    setFutureLoading(true);
    setFutureError(null);
    try {
      const res = await runFutureForecast({
        domain,
        model: futureModel,
        datasetId: selectedDatasetId,
        target: effectiveTarget,
        location: selectedLocation || undefined,
        geoFilters,
        horizon: Number(futureHorizon),
        featuresDir: getActiveFeaturesDir(),
        accessToken,
      });
      if (requestToken !== domainRequestToken.current) return;
      setFutureData(res);
      loadForecastHistory();
    } catch (err) {
      console.error('Future forecast error:', err);
      if (requestToken !== domainRequestToken.current) return;
      setFutureError(err.message || 'Future forecast request failed. Please verify backend service.');
    } finally {
      futureInFlightRef.current = false;
      setFutureLoading(false);
    }
  };


  const handleUseDemoDataset = () => {
    setCustomFeaturesDir(null);
    setSelectedTargetOverride(null);
    setUploadInfo(null);
    setUploadValidation(null);
    setUploadProcess(null);
    setUploadTargetConfirmation(null);
    setSelectedUploadTarget('');
    setUploadError(null);
    setUploadFile(null);
    const demoId = domain === 'retail' ? 'demo_retail' : 'demo_electricity';
    setSelectedDatasetId(demoId);
    handleRunForecast(model, domain, demoId);
  };

  const finalizePreparedUpload = async (processed, datasetId, targetDomain, confirmedMapping = null) => {
    setUploadProcess(processed);
    setUploadTargetConfirmation(null);
    setShowManualMappingEditor(false);

    if (confirmedMapping && (confirmedMapping.target || confirmedMapping.timeColumn)) {
      recordConfirmedMapping(datasetId, confirmedMapping);
    }

    if (!processed.features_ready || !processed.features_dir) {
      throw new Error(
        processed.features_error
          || 'Dataset was cleaned, but forecasting feature splits could not be generated. Ensure sufficient chronological history.',
      );
    }

    const detFreq = processed.detected_frequency || processed.preprocessing_summary?.detected_frequency;
    const freqPresets = (detFreq && FREQUENCY_HORIZON_PRESETS[detFreq]) || FUTURE_HORIZON_PRESETS[targetDomain] || [7];
    setCustomFeaturesDir(processed.features_dir);
    setDomain(targetDomain);
    setFutureHorizon(freqPresets[0]);
    await loadDatasets(targetDomain, datasetId);
    await handleDatasetChange(datasetId, targetDomain, 'auto_select');
  };

  const handleConfirmUploadTarget = async (confirmedTarget, confirmedTimeCol = selectedUploadTimeCol) => {
    if (!uploadTargetConfirmation?.datasetId || !confirmedTarget) return;
    const chosenTime = confirmedTimeCol || uploadTargetConfirmation.timeColumn || undefined;
    setUploadLoading(true);
    setUploadError(null);
    try {
      const token = accessToken;
      const revalidated = await validateDataset({
        datasetId: uploadTargetConfirmation.datasetId,
        domain: uploadTargetConfirmation.domain,
        accessToken: token,
        target: confirmedTarget,
        timeColumn: chosenTime,
      });
      setUploadValidation(revalidated);
      if (revalidated?.is_valid === false) {
        const logDetail = revalidated.explanation || (revalidated.validation_logs || []).join(' ');
        setUploadError(logDetail || 'Selected timestamp/target mapping failed schema validation.');
        return;
      }
      const processed = await preprocessDataset({
        datasetId: uploadTargetConfirmation.datasetId,
        accessToken: token,
        target: confirmedTarget,
        timeColumn: chosenTime,
      });
      await finalizePreparedUpload(processed, uploadTargetConfirmation.datasetId, uploadTargetConfirmation.domain, {
        target: confirmedTarget,
        timeColumn: chosenTime,
      });
    } catch (err) {
      console.error('Target confirmation preprocessing error:', err);
      setUploadError(err.message || 'Unable to preprocess dataset with selected target.');
    } finally {
      setUploadLoading(false);
    }
  };

  const handleUploadAndPrepare = async () => {
    if (!uploadFile) {
      setUploadError('Please select a CSV or Excel file to upload.');
      return;
    }
    setUploadLoading(true);
    setUploadError(null);
    setUploadInfo(null);
    setUploadValidation(null);
    setUploadProcess(null);
    setUploadTargetConfirmation(null);
    setSelectedUploadTarget('');
    setSelectedUploadTimeCol('');
    setShowManualMappingEditor(false);
    let uploadedDatasetId = null;
    let uploadedFilename = uploadFile?.name || 'Dataset';
    let uploadedColumns = [];
    let currentValidation = null;
    try {
      if (!accessToken) throw new Error('Please sign in with a Data Scientist or Admin account to upload a dataset.');
      const token = accessToken;
      const uploaded = await uploadDataset({
        file: uploadFile,
        domain: uploadDomain,
        accessToken: token,
      });
      uploadedDatasetId = uploaded.dataset_id;
      uploadedFilename = uploaded.filename || uploadedFilename;
      const detail = await getDatasetDetail({
        datasetId: uploaded.dataset_id,
        accessToken: token,
        previewRows: 5,
      });
      uploadedColumns = Array.isArray(detail.columns) ? detail.columns : [];
      setUploadInfo({ ...uploaded, columns: uploadedColumns, preview: detail.preview });

      const validation = await validateDataset({
        datasetId: uploaded.dataset_id,
        domain: uploadDomain,
        accessToken: token,
      });
      currentValidation = validation;
      setUploadValidation(validation);

      if (validation.is_valid === false) {
        const logDetail = validation.explanation || (validation.validation_logs || []).join(' ');
        setUploadError(
          `${logDetail || 'Dataset validation failed.'}`,
        );
        return;
      }

      const confCheck = shouldRequireMappingConfirmation(validation, null);
      if (confCheck.required) {
        const candidates = buildConfirmationTargetOptions(validation, null);
        const timeOptions = buildConfirmationTimeOptions(validation, uploadedColumns);
        const defaultChoice = candidates[0]?.name || validation.ambiguous_targets?.[0] || validation.target || '';
        const defaultTime = validation.time_column || timeOptions[0]?.name || '';
        setSelectedUploadTarget(defaultChoice);
        setSelectedUploadTimeCol(defaultTime);
        setUploadTargetConfirmation({
          datasetId: uploaded.dataset_id,
          domain: uploadDomain,
          filename: uploaded.filename,
          timeColumn: defaultTime,
          timeOptions,
          predictors: validation.predictors || [],
          candidates,
          needsTargetConfirmation: confCheck.needsTargetConfirmation,
          needsTimeConfirmation: confCheck.needsTimeConfirmation,
          warnings: validation.validation_warnings || [],
          actionableHints: validation.actionable_hints || [],
          actionableHint: confCheck.reasons[0]
            || 'Multiple plausible numeric target variables were detected. Please confirm which variable to forecast before feature generation.',
        });
        return;
      }

      const processed = await preprocessDataset({
        datasetId: uploaded.dataset_id,
        accessToken: token,
        target: validation.target || undefined,
        timeColumn: validation.time_column || undefined,
      });
      await finalizePreparedUpload(processed, uploaded.dataset_id, uploadDomain, {
        target: validation.target || undefined,
        timeColumn: validation.time_column || undefined,
      });
    } catch (err) {
      console.error('Upload pipeline error:', err);
      const errData = err.raw?.errors || err.errors;
      if (errData?.requires_target_selection && uploadedDatasetId) {
        const candidates = buildConfirmationTargetOptions(currentValidation, errData);
        const timeOptions = buildConfirmationTimeOptions(currentValidation, uploadedColumns);
        const defaultChoice = candidates[0]?.name || errData.ambiguous_targets?.[0] || '';
        const defaultTime = errData.time_column || currentValidation?.time_column || timeOptions[0]?.name || '';
        setSelectedUploadTarget(defaultChoice);
        setSelectedUploadTimeCol(defaultTime);
        setUploadTargetConfirmation({
          datasetId: uploadedDatasetId,
          domain: uploadDomain,
          filename: uploadedFilename,
          timeColumn: defaultTime,
          timeOptions,
          predictors: errData.predictors || currentValidation?.predictors || [],
          candidates,
          needsTargetConfirmation: true,
          needsTimeConfirmation: false,
          warnings: currentValidation?.validation_warnings || [],
          actionableHints: currentValidation?.actionable_hints || [],
          actionableHint: errData.actionable_hint || 'Select your preferred target column below and confirm to prepare features.',
        });
        setUploadError(null);
      } else {
        setUploadError(err.message || 'Dataset upload/processing failed.');
      }
    } finally {
      setUploadLoading(false);
    }
  };

  // Prepare chart series from predictions[]
  const chartData = forecastData?.predictions?.map((item) => {
    const act = item.actual !== undefined && item.actual !== null ? Number(item.actual) : null;
    const pred = item.predicted !== undefined && item.predicted !== null ? Number(item.predicted) : null;
    const absErr = act !== null && pred !== null ? Math.abs(act - pred) : null;
    return {
      rawTimestamp: item.timestamp,
      timestamp: formatTimestamp(item.timestamp),
      actual: act,
      predicted: pred,
      absError: absErr,
    };
  }) || [];

  const futureChartData = useMemo(() => {
    if (!futureData) return [];
    const points = [];
    const hist = sliceFutureHistoricalTail(
      futureData.historical_tail || [],
      futureData.horizon ?? futureHorizon,
    );
    const preds = futureData.predictions || [];

    // Add historical tail observations
    hist.forEach((item) => {
      points.push({
        rawTimestamp: item.timestamp,
        timestamp: formatTimestamp(item.timestamp),
        actual: item.actual !== undefined && item.actual !== null ? Number(item.actual) : null,
        predicted: null,
      });
    });

    // Bridge point to visually connect actual to predicted if historical exists
    if (hist.length > 0 && preds.length > 0) {
      const lastHist = points[points.length - 1];
      lastHist.predicted = lastHist.actual;
    }

    // Add future projections
    preds.forEach((item) => {
      points.push({
        rawTimestamp: item.timestamp,
        timestamp: formatTimestamp(item.timestamp),
        actual: null,
        predicted: item.predicted !== undefined && item.predicted !== null ? Number(item.predicted) : null,
      });
    });

    return points;
  }, [futureData]);

  const executedModel = forecastData?.model || null;
  const activeModelDisplay = autoSelectedModel === 'n/a'
    ? 'Auto Select (N/A — No Applicable Model)'
    : autoSelectedModel && (!executedModel || executedModel === autoSelectedModel)
      ? `${autoSelectedModel.replace('_', ' ')} (Auto Selected)`
      : (executedModel || model).replace('_', ' ');
  const recommendedDiffersModel = (
    compareData?.recommended_model &&
    executedModel &&
    String(compareData.recommended_model).toLowerCase() !== String(executedModel).toLowerCase()
  )
    ? compareData.recommended_model
    : null;

  const isExplainableModel = ['random_forest', 'xgboost', 'trend_xgboost', 'lstm', 'cnn_lstm', 'hybrid'].includes(forecastData?.model || model);
  const filteredRegistryDatasets = datasetsList.filter((ds) => {
    if (registryDomainFilter === 'all') return true;
    return ds.domain === registryDomainFilter;
  });

  const filteredHistoryRuns = historyRuns.filter((r) => {
    if (historyDomainFilter !== 'all' && r.domain !== historyDomainFilter) return false;
    if (historyTypeFilter !== 'all') {
      if (historyTypeFilter === 'future' && r.forecast_type !== 'future') return false;
      if (historyTypeFilter === 'test' && r.forecast_type === 'future') return false;
    }
    if (historySearch) {
      const q = historySearch.toLowerCase();
      const matchModel = String(r.model || '').toLowerCase().includes(q);
      const matchDomain = String(r.domain || '').toLowerCase().includes(q);
      const matchId = String(r.run_id || '').toLowerCase().includes(q);
      if (!matchModel && !matchDomain && !matchId) return false;
    }
    return true;
  });

  const runA = historyRuns.find((r) => r.run_id === compareRunAId);
  const runB = historyRuns.find((r) => r.run_id === compareRunBId);
  let rmseDelta = null;
  if (runA?.metrics?.rmse != null && runB?.metrics?.rmse != null && runA.metrics.rmse > 0) {
    rmseDelta = ((runB.metrics.rmse - runA.metrics.rmse) / runA.metrics.rmse) * 100;
  }

  const bestHistoricalRmse = historyRuns.reduce((best, r) => {
    if (r.metrics?.rmse != null && (best == null || r.metrics.rmse < best)) {
      return r.metrics.rmse;
    }
    return best;
  }, null);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20, fontFamily: THEME.font.sans }}>
      {/* ─── UNIFIED FORECASTING NAVIGATION HEADER ─── */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 16 }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <h1 style={{ fontSize: 26, fontWeight: 900, margin: 0, color: COLORS.text.primary, fontFamily: "'Space Grotesk', sans-serif", letterSpacing: '-0.02em' }}>
              Forecasting
            </h1>
            <span
              style={{
                background: THEME.accent.primarySubtle,
                color: COLORS.primary,
                border: `1px solid ${COLORS.primary}44`,
                borderRadius: 8,
                padding: '3px 10px',
                fontSize: 11,
                fontWeight: 800,
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
              }}
            >
              Unified Experience
            </span>
          </div>
          <p style={{ fontSize: 13, color: COLORS.text.secondary, margin: '4px 0 0' }}>
            Complete demand forecasting workspace, dataset management, and forecast history.
          </p>
        </div>
      </div>

      {/* ─── PRIMARY THREE TABS ─── */}
      <div
        style={{
          display: 'flex',
          gap: 8,
          borderBottom: `1px solid ${THEME.bg.border}`,
          paddingBottom: 0,
          overflowX: 'auto',
          alignItems: 'center',
        }}
      >
        {[
          { id: 'workspace', label: 'Forecast Workspace', icon: TrendingUp },
          { id: 'datasets', label: 'Datasets', icon: Database, count: datasetsList?.length },
          { id: 'history', label: 'Forecast History', icon: History, count: historyRuns?.length },
        ].map((tab) => {
          const Icon = tab.icon;
          const isSelected = primaryTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => handlePrimaryTabSwitch(tab.id)}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 9,
                padding: '10px 18px',
                borderRadius: `${THEME.radius.md} ${THEME.radius.md} 0 0`,
                border: `1px solid ${isSelected ? THEME.bg.border : 'transparent'}`,
                borderBottom: isSelected ? `2px solid ${THEME.accent.primaryLight}` : '2px solid transparent',
                background: isSelected ? THEME.bg.surface : 'transparent',
                color: isSelected ? THEME.text.primary : THEME.text.secondary,
                fontWeight: isSelected ? 600 : 500,
                fontSize: 13,
                cursor: 'pointer',
                transition: THEME.transition,
                whiteSpace: 'nowrap',
                marginBottom: -1,
              }}
            >
              <Icon size={16} strokeWidth={isSelected ? 2.2 : 1.8} style={{ color: isSelected ? THEME.accent.primaryLight : THEME.text.muted }} />
              <span>{tab.label}</span>
              {tab.count !== undefined && (
                <span
                  style={{
                    background: isSelected ? THEME.accent.primarySubtle : THEME.bg.surfaceSubtle,
                    color: isSelected ? THEME.accent.primaryLight : THEME.text.muted,
                    border: `1px solid ${isSelected ? THEME.accent.primaryBorder : THEME.bg.borderSubtle}`,
                    borderRadius: THEME.radius.full,
                    padding: '1px 7px',
                    fontSize: 11,
                    fontWeight: 600,
                  }}
                >
                  {tab.count}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* ─── 1. FORECAST WORKSPACE ─── */}
      {primaryTab === 'workspace' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20, fontFamily: THEME.font.sans }}>
          {/* Controls Header */}
          {/* ─── 1. Control Header & Domain Context ─── */}
      <div
        style={{
          background: COLORS.bg.card,
          border: `1px solid ${COLORS.bg.border}`,
          borderRadius: 16,
          padding: 24,
          display: 'flex',
          flexDirection: 'column',
          gap: 20,
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
          <div>
            <h1 style={{ fontSize: 24, fontWeight: 800, margin: 0, color: COLORS.text.primary, fontFamily: "'Space Grotesk', sans-serif" }}>
              SmartXSense Forecast Intelligence
            </h1>
            <p style={{ fontSize: 13, color: COLORS.text.secondary, margin: '4px 0 0', maxWidth: 800, lineHeight: 1.5 }}>
              {DOMAIN_CONTEXTS[domain]}
            </p>
          </div>
          <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
            <button
              onClick={() => handleRunForecast(model, domain)}
              disabled={forecastLoading || compareLoading || !forecastReadiness.canForecast}
              title={!forecastReadiness.canForecast ? forecastReadiness.blockingReason : undefined}
              style={{
                ...STYLES.btnPrimary,
                padding: '9px 18px',
                cursor: forecastLoading || compareLoading || !forecastReadiness.canForecast ? 'not-allowed' : 'pointer',
                opacity: forecastLoading || !forecastReadiness.canForecast ? 0.55 : 1,
              }}
            >
              <><Play size={14} fill="currentColor" /><span>{forecastLoading ? "Generating Forecast..." : "Run Forecast"}</span></>
            </button>
            <button
              onClick={() => handleRunForecast(model, domain, undefined, true)}
              disabled={forecastLoading || compareLoading || !forecastReadiness.canForecast}
              title={!forecastReadiness.canForecast ? forecastReadiness.blockingReason : "Force fresh model retraining and update artifact"}
              style={{
                background: 'transparent',
                color: COLORS.text.secondary,
                border: `1px solid ${COLORS.bg.border}`,
                borderRadius: 10,
                padding: '10px 14px',
                fontSize: 13,
                fontWeight: 600,
                cursor: forecastLoading || compareLoading || !forecastReadiness.canForecast ? 'not-allowed' : 'pointer',
                opacity: !forecastReadiness.canForecast ? 0.55 : 1,
                transition: 'all 0.2s',
              }}
            >
              Retrain
            </button>
            <button
              onClick={handleCompareModels}
              disabled={compareLoading || !forecastReadiness.canForecast}
              title={!forecastReadiness.canForecast ? forecastReadiness.blockingReason : undefined}
              style={{
                background: 'transparent',
                color: COLORS.primary,
                border: `1px solid ${COLORS.primary}`,
                borderRadius: 10,
                padding: '10px 20px',
                fontSize: 14,
                fontWeight: 700,
                cursor: compareLoading || !forecastReadiness.canForecast ? 'not-allowed' : 'pointer',
                opacity: !forecastReadiness.canForecast ? 0.55 : 1,
                transition: 'all 0.2s',
              }}
            >
              <><BarChart2 size={14} /><span>{compareLoading ? "Benchmarking..." : "Compare Models"}</span></>
            </button>
          </div>
        </div>

        {!forecastReadiness.canForecast && forecastReadiness.blockingReason && (
          <div style={{ background: `${COLORS.warning}16`, border: `1px solid ${COLORS.warning}55`, borderRadius: 10, padding: '10px 14px', color: '#fcd34d', fontSize: 12, lineHeight: 1.5 }}>
            <strong>Forecasting Paused Until Resolved:</strong> {forecastReadiness.blockingReason}
          </div>
        )}

        {/* Form Controls */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 16 }}>
          {/* Domain Selector */}
          <div>
            <label style={{ display: 'block', fontSize: 12, fontWeight: 700, color: COLORS.text.secondary, marginBottom: 8, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Target Domain
            </label>
            <div style={{ display: 'flex', gap: 8 }}>
              {[
                { id: 'retail', label: 'Retail Demand', sub: 'Sales & Inventory' },
                { id: 'electricity', label: 'Electricity Load', sub: 'Electricity Demand (MW)' },
              ].map((d) => (
                <button
                  key={d.id}
                  onClick={() => handleDomainSwitch(d.id)}
                  style={{
                    flex: 1,
                    padding: '10px 14px',
                    borderRadius: 10,
                    border: `1px solid ${domain === d.id ? COLORS.primary : COLORS.bg.border}`,
                    background: domain === d.id ? `${COLORS.primary}18` : COLORS.bg.dark,
                    color: domain === d.id ? COLORS.primary : COLORS.text.secondary,
                    cursor: 'pointer',
                    textAlign: 'left',
                    fontWeight: 700,
                    fontSize: 13,
                    transition: 'all 0.2s',
                  }}
                >
                  <div>{d.label}</div>
                  <div style={{ fontSize: 11, color: COLORS.text.muted, fontWeight: 400, marginTop: 2 }}>{d.sub}</div>
                </button>
              ))}
            </div>
          </div>

          {/* Dataset Selector */}
          <div>
            <label style={{ display: 'block', fontSize: 12, fontWeight: 700, color: COLORS.text.secondary, marginBottom: 8, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Dataset {datasetsLoading && '(Loading...)'}
            </label>
            <select
              value={selectedDatasetId || ''}
              onChange={(e) => handleDatasetChange(e.target.value)}
              disabled={datasetsLoading || datasetsList.length === 0}
              style={{
                width: '100%',
                background: COLORS.bg.dark,
                border: `1px solid ${COLORS.bg.border}`,
                borderRadius: 10,
                padding: '12px 16px',
                color: COLORS.text.primary,
                fontSize: 14,
                fontWeight: 600,
                outline: 'none',
              }}
            >
              {datasetsList.length === 0 ? (

                <option value="">No datasets available</option>
              ) : (
                datasetsList.map((d) => {
                  // Build a meaningful identity suffix for uploaded datasets.
                  // Prefer content_hash prefix (6 hex chars) so identical files
                  // resolve to the same label; fall back to dataset_id prefix.
                  let suffix = d.is_demo ? '(Demo)' : '';
                  if (!d.is_demo && d.dataset_id) {
                    const hashPrefix = d.content_hash
                      ? `#${d.content_hash.slice(0, 6)}`
                      : d.dataset_id.slice(0, 8);
                    suffix = `(Uploaded ${hashPrefix})`;
                  }
                  const available = isDatasetAvailable(d);
                  return (
                    <option key={d.dataset_id} value={d.dataset_id} disabled={!available}>
                      {d.filename || d.dataset_id} {suffix}{available ? '' : ' — Unavailable (re-upload required)'}
                    </option>
                  );
                })
              )}

            </select>
          </div>

          {/* Model Selector */}
          <div>
            <label style={{ display: 'block', fontSize: 12, fontWeight: 700, color: COLORS.text.secondary, marginBottom: 8, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Forecasting Model
            </label>
            <select
              value={model}
              onChange={(e) => {
                const selected = e.target.value;
                setModel(selected);
                handleRunForecast(selected, domain);
              }}
              style={{
                width: '100%',
                background: COLORS.bg.dark,
                border: `1px solid ${COLORS.bg.border}`,
                borderRadius: 10,
                padding: '12px 16px',
                color: COLORS.text.primary,
                fontSize: 14,
                fontWeight: 600,
                outline: 'none',
              }}
            >
              <option value="auto_select">Auto Select / Best Model (Validation Recommended)</option>
              <option value="naive">Naive (Reference Baseline)</option>
              <option value="seasonal_naive">Seasonal Naive (Periodic Baseline)</option>
              <option value="arima">ARIMA (Autoregressive Integrated Moving Average)</option>
              <option value="sarima">SARIMA (Seasonal ARIMA)</option>
              <option value="random_forest">Random Forest (Tree Ensemble)</option>
              <option value="xgboost">XGBoost (Gradient Boosted Trees)</option>
              <option value="trend_xgboost">Trend XGBoost (Piecewise Trend + Detrending)</option>
              <option value="lstm">LSTM (PyTorch Deep Sequence)</option>
              <option value="cnn_lstm">CNN-LSTM (Deep Hybrid Sequence)</option>
              <option value="hybrid">Hybrid Ensemble (Validation-Weighted)</option>
            </select>
          </div>

          {/* Active Status Display */}
          <div style={{ background: COLORS.bg.dark, borderRadius: 10, padding: '12px 16px', border: `1px solid ${COLORS.bg.border}`, display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
            <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase', letterSpacing: '0.05em' }}>Dataset & Artifact Status</div>
            <div style={{ fontSize: 14, fontWeight: 700, color: COLORS.text.primary, marginTop: 4, fontFamily: "'Space Mono', monospace" }}>
              {(() => {
                const activeDs = datasetsList.find((d) => d.dataset_id === selectedDatasetId);
                if (activeDs) {
                  return `${activeDs.filename} ${activeDs.is_demo ? '(Demo)' : '(Uploaded)'}`;
                }
                return customFeaturesDir ? 'Uploaded Dataset' : `Demo Dataset: ${domain.toUpperCase()}`;
              })()}
            </div>
            <div style={{ fontSize: 12, color: COLORS.text.secondary, marginTop: 2, display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 6 }}>
              <span>
                Active Model: <span style={{ color: COLORS.primary, fontWeight: 700, textTransform: 'capitalize' }}>{activeModelDisplay}</span>
                {recommendedDiffersModel && (
                  <span style={{ color: COLORS.text.muted, marginLeft: 8, textTransform: 'capitalize' }}>
                    (Recommended: {recommendedDiffersModel.replace('_', ' ')})
                  </span>
                )}
              </span>
              {forecastData?.execution && (
                <span style={{ fontSize: 11, color: forecastData.execution.artifact_reused ? COLORS.success : COLORS.warning, fontWeight: 700 }}>
                  {forecastData.execution.artifact_reused ? 'Artifact Reused' : 'Model Trained'} ({forecastData.execution.execution_time_ms} ms)
                </span>
              )}
            </div>
          </div>

          {/* Quick Location Selector (when dataset has geography) */}
          {geoMeta?.has_geography && geoMeta?.available_locations?.length > 0 && (
            <div>
              <label style={{ display: 'block', fontSize: 12, fontWeight: 700, color: COLORS.text.secondary, marginBottom: 8, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Location {selectedLocation ? `(${selectedLocation})` : '(All)'}
              </label>
              <select
                value={selectedLocation || ''}
                onChange={(e) => {
                  const loc = e.target.value;
                  if (!loc) {
                    handleLocationChange({ country: '', state: '', district: '', region: '', city: '', location: '' }, '');
                  } else {
                    handleLocationChange({ ...geoFilters, location: loc }, loc);
                  }
                }}
                style={{
                  width: '100%',
                  background: COLORS.bg.dark,
                  border: `1px solid ${selectedLocation ? COLORS.primary : COLORS.bg.border}`,
                  borderRadius: 10,
                  padding: '12px 16px',
                  color: COLORS.text.primary,
                  fontSize: 14,
                  fontWeight: 600,
                  outline: 'none',
                }}
              >
                <option value="" disabled={geoMeta.allow_aggregate === false}>
                  {geoMeta.dataset_format === 'wide_multiseries'
                    ? (geoMeta.allow_aggregate === false ? 'Aggregate Disabled' : '-- All (Aggregate) --')
                    : '-- All Geographies --'}
                </option>
                {geoMeta.available_locations.map((loc) => (
                  <option key={loc} value={loc}>{loc}</option>
                ))}
              </select>
            </div>
          )}
        </div>

        {/* ─── Auto Select Explanation Banner ─── */}
        {autoSelectedModel && autoSelectedModel !== 'n/a' && (
          <div style={{ background: `${COLORS.success}15`, border: `1px solid ${COLORS.success}44`, borderRadius: 10, padding: '14px 18px', display: 'flex', alignItems: 'center', gap: 14 }}>
            <Sparkles size={20} style={{ color: THEME.semantic.warning }} />
            <div>
              <div style={{ fontSize: 14, fontWeight: 700, color: COLORS.success }}>
                Auto Select Recommendation: <span style={{ textTransform: 'capitalize' }}>{autoSelectedModel.replace('_', ' ')}</span>
              </div>
              <div style={{ fontSize: 13, color: COLORS.text.primary, marginTop: 2, lineHeight: 1.4 }}>
                SmartXSense compared candidate models using validation RMSE and selected <strong>{autoSelectedModel.replace('_', ' ').toUpperCase()}</strong> as the best-performing candidate. The held-out test set remains reserved strictly for final evaluation.
              </div>
            </div>
          </div>
        )}

        {autoSelectedModel === 'n/a' && (
          <div style={{ background: `${COLORS.warning}15`, border: `1px solid ${COLORS.warning}44`, borderRadius: 10, padding: '14px 18px', display: 'flex', alignItems: 'flex-start', gap: 14 }}>
            <AlertTriangle size={20} style={{ color: THEME.semantic.warning }} />
            <div>
              <div style={{ fontSize: 14, fontWeight: 700, color: COLORS.warning }}>
                Auto Select: N/A — No Applicable Forecasting Model
              </div>
              <div style={{ fontSize: 13, fontWeight: 600, color: COLORS.text.primary, marginTop: 4, lineHeight: 1.4 }}>
                {autoSelectReason?.criterion ||
                  `${autoSelectReason?.training_observations ?? geoMeta?.training_observations ?? geoMeta?.training_rows ?? (geoMeta?.filtered_rows ? Math.floor(geoMeta.filtered_rows * 0.70) : 0)} usable training observations available; minimum model requirements are not met.`}
              </div>
              <div style={{ fontSize: 12, color: COLORS.text.secondary || '#94a3b8', marginTop: 4, lineHeight: 1.4 }}>
                {autoSelectReason?.explanation ||
                  'Forecasting cannot be performed for the selected location because the available training history does not satisfy the minimum requirements of the applicable models.'}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* ARIMA / SARIMA Applicability Notice */}
      {modelApplicabilityNotice && (
        <div
          role="status"
          style={{
            background: modelApplicabilityNotice.variant === 'success'
              ? `${COLORS.success}15`
              : modelApplicabilityNotice.variant === 'info'
                ? 'rgba(56, 189, 248, 0.1)'
                : `${COLORS.warning}15`,
            border: `1px solid ${
              modelApplicabilityNotice.variant === 'success'
                ? `${COLORS.success}44`
                : modelApplicabilityNotice.variant === 'info'
                  ? 'rgba(56, 189, 248, 0.35)'
                  : `${COLORS.warning}44`
            }`,
            borderRadius: 12,
            padding: '14px 18px',
            display: 'flex',
            alignItems: 'flex-start',
            gap: 12,
          }}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            <div style={{
              fontSize: 14,
              fontWeight: 700,
              color: modelApplicabilityNotice.variant === 'success'
                ? COLORS.success
                : modelApplicabilityNotice.variant === 'info'
                  ? THEME.semantic.info
                  : COLORS.warning,
            }}>
              {modelApplicabilityNotice.title}
            </div>
            {modelApplicabilityNotice.kind === 'insufficient' && (
              <div style={{ fontSize: 12, color: COLORS.text.secondary, display: 'flex', flexWrap: 'wrap', gap: 16 }}>
                {modelApplicabilityNotice.selectedCity && (
                  <span>Selected City: <strong style={{ color: COLORS.text.primary }}>{modelApplicabilityNotice.selectedCity}</strong></span>
                )}
                {modelApplicabilityNotice.availableObs != null && (
                  <span>Available Training Observations: <strong style={{ color: COLORS.text.primary }}>{modelApplicabilityNotice.availableObs}</strong></span>
                )}
                {modelApplicabilityNotice.requiredObs != null && (
                  <span>Required Training Observations: <strong style={{ color: COLORS.text.primary }}>{modelApplicabilityNotice.requiredObs}</strong></span>
                )}
              </div>
            )}
            <div style={{ fontSize: 13, color: COLORS.text.primary, lineHeight: 1.45 }}>
              {modelApplicabilityNotice.message}
            </div>
            {Array.isArray(modelApplicabilityNotice.requirements) && modelApplicabilityNotice.requirements.length > 0 && (
              <ul style={{ margin: '4px 0 0', paddingLeft: 18, fontSize: 12, color: COLORS.text.secondary, lineHeight: 1.55 }}>
                {modelApplicabilityNotice.requirements.map((req) => (
                  <li key={req}>{req}</li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      {/* Presentation-Safe Error Alert */}
      {forecastError && (
        <div style={{ background: `${COLORS.accent}18`, border: `1px solid ${COLORS.accent}44`, borderRadius: 12, padding: '16px 20px', color: COLORS.accent, fontSize: 14, fontWeight: 600 }}>
          <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}><AlertTriangle size={15} style={{ flexShrink: 0 }} /><span>{forecastError}</span></span>
        </div>
      )}

      {/* ─── Forecast Summary Context Banner ─── */}
      {forecastData?.dataset_context && (
        <div
          style={{
            background: COLORS.bg.card,
            border: `1px solid ${COLORS.primary}44`,
            borderRadius: 12,
            padding: '12px 16px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 12,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
            <FileText size={18} style={{ color: THEME.text.muted }} />
            <div>
              <div style={{ fontSize: 14, fontWeight: 700, color: COLORS.text.primary }}>
                Forecast Summary Context: {forecastData.dataset_context.dataset_name}
              </div>
              <div style={{ fontSize: 12, color: COLORS.text.secondary, marginTop: 2 }}>
                Dataset ID: <strong style={{ color: COLORS.primary, fontFamily: "'Space Mono', monospace" }}>{forecastData.dataset_context.dataset_id}</strong> | Hash: <strong style={{ color: COLORS.secondary, fontFamily: "'Space Mono', monospace" }}>{forecastData.dataset_context.dataset_hash}</strong> | Target: <strong style={{ color: COLORS.primary }}>{forecastData.dataset_context.target}</strong> | Scope: <strong style={{ color: COLORS.success }}>{forecastData.dataset_context.geography_label}</strong> {forecastData.dataset_context.rows_used > 0 ? `(${formatNumber(forecastData.dataset_context.rows_used, 0)} rows used)` : ''}
              </div>
            </div>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span style={{ fontSize: 12, color: COLORS.text.secondary }}>Model: <strong style={{ color: COLORS.text.primary, textTransform: 'capitalize' }}>{forecastData.dataset_context.model}</strong></span>
            <span
              style={{
                background: forecastData.dataset_context.artifact_reused ? `${COLORS.success}22` : `${COLORS.warning}22`,
                color: forecastData.dataset_context.artifact_reused ? COLORS.success : COLORS.warning,
                border: `1px solid ${forecastData.dataset_context.artifact_reused ? COLORS.success : COLORS.warning}44`,
                padding: '2px 8px',
                borderRadius: 6,
                fontSize: 11,
                fontWeight: 700,
              }}
            >
              {forecastData.dataset_context.artifact_reused ? 'Artifact Reused' : 'Model Trained'}
            </span>
          </div>
        </div>
      )}

          {/* Workspace Sub-Views Navigation */}
          <div
            style={{
              display: 'flex',
              gap: 8,
              borderBottom: `1px solid ${THEME.bg.border}`,
              paddingBottom: 8,
              overflowX: 'auto',
              alignItems: 'center',
            }}
          >
            {[
              { id: 'forecast', label: 'Forecast & Evaluation', icon: LineChartIcon },
              { id: 'comparison', label: 'Model Comparison', icon: BarChart2, count: compareData?.ranking?.length },
              { id: 'future', label: 'Future Horizon', icon: Calendar, tag: futureData ? `h=${futureData.horizon}` : null },
              { id: 'xai', label: 'Explainability (XAI)', icon: Sparkles },
            ].map((subTab) => {
              const Icon = subTab.icon;
              const isSelected = workspaceSubView === subTab.id;
              return (
                <button
                  key={subTab.id}
                  type="button"
                  onClick={() => handleWorkspaceSubViewSwitch(subTab.id)}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 8,
                    padding: '8px 14px',
                    borderRadius: THEME.radius.md,
                    border: `1px solid ${isSelected ? THEME.accent.primaryBorder : 'transparent'}`,
                    background: isSelected ? THEME.accent.primarySubtle : 'transparent',
                    color: isSelected ? THEME.accent.primaryLight : THEME.text.secondary,
                    fontWeight: isSelected ? 600 : 500,
                    fontSize: 13,
                    cursor: 'pointer',
                    whiteSpace: 'nowrap',
                    transition: THEME.transition,
                  }}
                >
                  <Icon size={15} style={{ color: isSelected ? THEME.accent.primaryLight : THEME.text.muted }} />
                  <span>{subTab.label}</span>
                  {subTab.count != null && subTab.count > 0 && (
                    <span
                      style={{
                        fontSize: 11,
                        background: isSelected ? THEME.accent.primaryBorder : THEME.bg.surfaceSubtle,
                        color: isSelected ? THEME.accent.primaryLight : THEME.text.muted,
                        padding: '1px 6px',
                        borderRadius: THEME.radius.full,
                        fontWeight: 600,
                      }}
                    >
                      {subTab.count}
                    </span>
                  )}
                  {subTab.tag && (
                    <span
                      style={{
                        fontSize: 11,
                        background: THEME.semantic.warningBg,
                        color: THEME.semantic.warning,
                        border: `1px solid ${THEME.semantic.warningBorder}`,
                        padding: '1px 6px',
                        borderRadius: THEME.radius.full,
                        fontWeight: 600,
                      }}
                    >
                      {subTab.tag}
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          {/* Sub-view Content */}
          {/* ─── TAB 1: FORECAST & RESULTS ─── */}
      {workspaceSubView === "forecast" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 24 }}>
          {/* ─── 2. Compact Forecast Summary Header ─── */}
      {forecastData && (
        <div style={{ background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 14, padding: '16px 20px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
          <div>
            <span style={{ fontSize: 16, fontWeight: 800, color: COLORS.text.primary }}>
              {domain === 'retail' ? 'Retail Sales Demand Forecast' : 'Electricity System Load Forecast'}
            </span>
            <div style={{ fontSize: 12, color: COLORS.text.secondary, marginTop: 2 }}>
              Target Variable: <span style={{ color: COLORS.primary, fontWeight: 700 }}>{forecastData.target}</span> • Dataset: <span style={{ color: COLORS.text.primary }}>{datasetsList.find((d) => d.dataset_id === selectedDatasetId)?.filename || forecastData?.dataset_context?.dataset_name || `Demo Dataset (${domain})`}</span>
            </div>
          </div>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
            <span style={{ background: COLORS.bg.dark, border: `1px solid ${COLORS.bg.border}`, color: COLORS.primary, padding: '4px 12px', borderRadius: 8, fontSize: 12, fontWeight: 700, fontFamily: "'Space Mono', monospace" }}>
              Model: {forecastData.model?.replace('_', ' ').toUpperCase()}
            </span>
            <span style={{ background: COLORS.bg.dark, border: `1px solid ${COLORS.bg.border}`, color: COLORS.success, padding: '4px 12px', borderRadius: 8, fontSize: 12, fontWeight: 700, fontFamily: "'Space Mono', monospace" }}>
              {forecastData.prediction_count || chartData.length} Forecast Points
            </span>
            <button
              type="button"
              onClick={() => handleExport('test', 'csv')}
              style={{
                background: COLORS.bg.dark,
                border: `1px solid ${COLORS.bg.border}`,
                color: COLORS.text.primary,
                borderRadius: 8,
                padding: '6px 12px',
                fontSize: 12,
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              Export CSV
            </button>
            <button
              type="button"
              onClick={() => handleExport('test', 'json')}
              style={{
                background: COLORS.bg.dark,
                border: `1px solid ${COLORS.bg.border}`,
                color: COLORS.primary,
                borderRadius: 8,
                padding: '6px 12px',
                fontSize: 12,
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              Export JSON
            </button>
          </div>
        </div>
      )}

      {exportStatus && (
        <div style={{ fontSize: 12, color: COLORS.text.secondary, padding: '0 4px' }}>
          {exportStatus}
        </div>
      )}

      {/* ─── 3. Metric Cards with Tooltip Explanations ─── */}
      {/* ─── 3. Metric Cards & Baseline Comparison ─── */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 14 }}>
        {[
          {
            label: 'MAE',
            title: 'Mean Absolute Error',
            value: formatNumber(forecastData?.test_metrics?.mae),
            desc: 'Average absolute prediction error between forecast and actuals.',
            color: COLORS.primary,
          },
          {
            label: 'RMSE',
            title: 'Root Mean Squared Error',
            value: formatNumber(forecastData?.test_metrics?.rmse),
            sub: forecastData?.baseline_metrics ? `Baseline: ${formatNumber(forecastData.baseline_metrics.rmse)} (${forecastData.improvement_pct ?? 0}% imp)` : null,
            desc: 'Root mean squared error penalizing larger forecasting deviations.',
            color: COLORS.secondary,
          },
          {
            label: 'MAPE',
            title: 'Mean Abs % Error',
            value: formatMape(forecastData?.test_metrics?.mape),
            desc: 'Average percentage forecasting error across test horizon.',
            color: COLORS.warning,
          },
          {
            label: 'SMAPE / WAPE',
            title: 'Symmetric & Weighted MAPE',
            value: `${formatMape(forecastData?.test_metrics?.smape)} / ${formatMape(forecastData?.test_metrics?.wape)}`,
            desc: 'Symmetric (SMAPE) and Weighted (WAPE) percentage errors (stable near zero).',
            color: COLORS.success,
          },
          {
            label: 'R² Score',
            title: 'Coefficient of Determination',
            value: formatNumber(forecastData?.test_metrics?.r2, 4),
            desc: 'Explained variance / goodness of fit (1.0 = perfect fit).',
            color: (forecastData?.test_metrics?.r2 ?? 0) < 0 ? COLORS.accent : COLORS.warning,
          },
          {
            label: 'Forecast Quality',
            title: 'Overall Model Readiness',
            value: forecastData?.forecast_quality || ((forecastData?.test_metrics?.r2 ?? 0) < 0 ? 'Needs Improvement' : 'Good'),
            desc: 'Validation-checked model readiness status.',
            color: (forecastData?.forecast_quality === 'Needs Improvement' || (forecastData?.test_metrics?.r2 ?? 0) < 0) ? COLORS.accent : COLORS.success,
          },
        ].map((m, idx) => (
          <div
            key={idx}
            style={{
              background: COLORS.bg.card,
              border: `1px solid ${COLORS.bg.border}`,
              borderRadius: 14,
              padding: '16px',
              position: 'relative',
              display: 'flex',
              flexDirection: 'column',
              justifyContent: 'space-between',
            }}
          >
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: 11, fontWeight: 700, color: COLORS.text.secondary, textTransform: 'uppercase', letterSpacing: '0.08em' }}>
                  {m.label}
                </span>
                <span style={{ fontSize: 11, color: COLORS.text.muted }} title={m.desc}>ℹ️</span>
              </div>
              <div style={{ fontSize: 20, fontWeight: 800, color: m.color, fontFamily: "'Space Mono', monospace", margin: '6px 0' }}>
                {forecastLoading ? '...' : m.value}
              </div>
              {m.sub && (
                <div style={{ fontSize: 10, color: COLORS.text.muted, marginTop: 2 }}>
                  {m.sub}
                </div>
              )}
            </div>
            <div style={{ fontSize: 10, color: COLORS.text.muted, marginTop: 6, lineHeight: 1.3 }}>
              {m.desc}
            </div>
          </div>
        ))}
      </div>


      {/* ─── Performance Interpretation Banner ─── */}
      {forecastData?.test_metrics && (
        <div style={{ background: COLORS.bg.dark, border: `1px solid ${COLORS.bg.border}`, borderRadius: 12, padding: '12px 18px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
          <div style={{ fontSize: 13, color: COLORS.text.secondary }}>
            <strong style={{ color: COLORS.text.primary }}>Performance Interpretation (Held-Out Test Set):</strong> Test MAPE is <span style={{ color: COLORS.success, fontWeight: 700 }}>{formatMape(forecastData.test_metrics.mape)}</span> with R² of <span style={{ color: COLORS.warning, fontWeight: 700 }}>{formatNumber(forecastData.test_metrics.r2, 4)}</span>.
          </div>
          <span style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Evaluation Split: Held-Out Test Data
          </span>
        </div>
      )}

      {/* ─── AI Explanation / Explainable AI Section ─── */}
      {forecastData?.llm_explanation && (
        <div
          style={{
            background: COLORS.bg.card,
            border: `1px solid ${COLORS.primary}66`,
            borderRadius: 16,
            padding: 24,
            display: 'flex',
            flexDirection: 'column',
            gap: 16,
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <Sparkles size={18} style={{ color: THEME.accent.primaryLight }} />
              <h3 style={{ fontSize: 18, fontWeight: 800, color: COLORS.text.primary, margin: 0, fontFamily: "'Space Grotesk', sans-serif" }}>
                AI Explanation
              </h3>
            </div>
          </div>

          {/* Natural Language Explanation Text — rendered as structured sections */}
          <div
            style={{
              background: COLORS.bg.dark,
              border: `1px solid ${COLORS.bg.border}`,
              borderRadius: 12,
              padding: 18,
              fontSize: 14,
              color: COLORS.text.primary,
              lineHeight: 1.6,
            }}
          >
            {renderMarkdownExplanation(forecastData.llm_explanation.explanation)}
          </div>


          {/* Structured Summary Cards */}
          {forecastData.llm_explanation.structured_summary && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 14, marginTop: 4 }}>
              {/* Selected Forecast Model */}
              <div style={{ background: COLORS.bg.dark, border: `1px solid ${COLORS.bg.border}`, borderRadius: 10, padding: 14 }}>
                <div style={{ fontSize: 11, fontWeight: 700, color: COLORS.primary, textTransform: 'uppercase', marginBottom: 4 }}>
                  Selected Forecast Model
                </div>
                <div style={{ fontSize: 14, fontWeight: 700, color: COLORS.text.primary }}>
                  {forecastData.llm_explanation.structured_summary.selected_model?.replace('_', ' ').toUpperCase()}
                </div>
                <div style={{ fontSize: 12, color: COLORS.text.secondary, marginTop: 4 }}>
                  Basis: {forecastData.llm_explanation.structured_summary.selection_reason}
                </div>
              </div>

              {/* Performance Summary */}
              <div style={{ background: COLORS.bg.dark, border: `1px solid ${COLORS.bg.border}`, borderRadius: 10, padding: 14 }}>
                <div style={{ fontSize: 11, fontWeight: 700, color: COLORS.success, textTransform: 'uppercase', marginBottom: 4 }}>
                  Performance Summary
                </div>
                <div style={{ fontSize: 12, color: COLORS.text.secondary, lineHeight: 1.5 }}>
                  {(() => {
                    const perfSummary = forecastData.llm_explanation.structured_summary.performance_summary || {};
                    const r2Val = forecastData.test_metrics?.r2 ?? perfSummary.r2;
                    const hasR2 = typeof r2Val === 'number' && Number.isFinite(r2Val);
                    const impVal = forecastData.improvement_pct ?? perfSummary.baseline_improvement_pct;
                    const hasImp = typeof impVal === 'number' && Number.isFinite(impVal);
                    return (
                      <>
                        R²: <strong style={{ color: COLORS.text.primary }}>{hasR2 ? `${formatNumber(r2Val, 4)} (${(r2Val * 100).toFixed(2)}%)` : 'N/A'}</strong>
                        <br />
                        Baseline Imp: <strong style={{ color: COLORS.success }}>{hasImp ? `${impVal}%` : 'N/A'}</strong>
                      </>
                    );
                  })()}
                </div>
              </div>

              {/* Important Drivers */}
              <div style={{ background: COLORS.bg.dark, border: `1px solid ${COLORS.bg.border}`, borderRadius: 10, padding: 14 }}>
                <div style={{ fontSize: 11, fontWeight: 700, color: COLORS.warning, textTransform: 'uppercase', marginBottom: 4 }}>
                  Important Signals (SHAP)
                </div>
                <div style={{ fontSize: 12, color: COLORS.text.secondary, lineHeight: 1.5 }}>
                  {(() => {
                    const drivers = forecastData.llm_explanation.structured_summary.important_drivers || [];
                    const shapAvailable = forecastData.shap_status !== 'unavailable' && drivers.length > 0;
                    if (shapAvailable) {
                      return drivers.map(formatFeatureName).join(', ');
                    }
                    return 'SHAP explanation unavailable';
                  })()}
                </div>
              </div>

              {/* Data Quality & Reliability */}
              <div style={{ background: COLORS.bg.dark, border: `1px solid ${COLORS.bg.border}`, borderRadius: 10, padding: 14 }}>
                <div style={{ fontSize: 11, fontWeight: 700, color: COLORS.secondary, textTransform: 'uppercase', marginBottom: 4 }}>
                  Data Quality & Reliability
                </div>
                <div style={{ fontSize: 12, color: COLORS.text.secondary, lineHeight: 1.4 }}>
                  {forecastData.llm_explanation.structured_summary.data_quality_warnings?.slice(0, 3).map((w, idx) => (
                    <div key={idx}>• {w}</div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      )}


      {/* ─── 4. Hybrid Component Weights Visualization ─── */}
      {forecastData?.model === 'hybrid' && forecastData?.weights && (
        <div style={{ background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 16, padding: 20 }}>
          <div style={{ fontSize: 14, fontWeight: 700, color: COLORS.text.primary, marginBottom: 4 }}>
            Ensemble Component Weights (Validation Derived)
          </div>
          <div style={{ fontSize: 12, color: COLORS.text.secondary, marginBottom: 14 }}>
            Hybrid ensemble weights are derived automatically from inverse validation RMSE performance.
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
            {Object.entries(forecastData.weights).map(([comp, w]) => {
              const pct = Number(w) * 100;
              return (
                <div key={comp} style={{ background: COLORS.bg.dark, borderRadius: 10, padding: '10px 14px', border: `1px solid ${COLORS.bg.border}` }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, fontWeight: 700, color: COLORS.text.primary, marginBottom: 6 }}>
                    <span style={{ textTransform: 'capitalize' }}>{comp.replace('_', ' ')}</span>
                    <span style={{ color: COLORS.primary, fontFamily: "'Space Mono', monospace" }}>{pct.toFixed(1)}%</span>
                  </div>
                  <div style={{ background: COLORS.bg.border, height: 6, borderRadius: 3, overflow: 'hidden' }}>
                    <div style={{ width: `${pct}%`, height: '100%', background: THEME.accent.primaryLight, borderRadius: 3 }} />
                  </div>
                </div>
              );
            })}
          </div>
          {forecastData.adaptive_selection && (
            <div style={{ marginTop: 14, padding: 12, borderRadius: 10, background: `${COLORS.primary}10`, border: `1px solid ${COLORS.primary}33`, color: COLORS.text.secondary, fontSize: 13 }}>
              <strong style={{ color: COLORS.primary }}>Validation-only adaptive decision:</strong>{' '}
              {forecastData.adaptive_selection.selection_reason}
              <div style={{ marginTop: 4 }}>Selected model: <strong style={{ color: COLORS.text.primary, textTransform: 'capitalize' }}>{forecastData.selected_model?.replace('_', ' ')}</strong>. Held-out test metrics are reported only after this decision.</div>
            </div>
          )}
        </div>
      )}

      {/* ─── 5. Actual vs Predicted Line Chart ─── */}
      <div style={{ background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 16, padding: 24 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 20, flexWrap: 'wrap', gap: 10 }}>
          <div>
            <h3 style={{ fontSize: 16, fontWeight: 700, color: COLORS.text.primary, margin: 0, display: 'flex', alignItems: 'center', gap: 8 }}>
              <span>Actual vs Predicted Demand Series (Held-Out Test Set)</span>
              {selectedLocation && (
                <span style={{ fontSize: 12, fontWeight: 700, color: COLORS.success, background: `${COLORS.success}20`, padding: '2px 8px', borderRadius: 6, border: `1px solid ${COLORS.success}44` }}>
                  {selectedLocation}
                </span>
              )}
            </h3>
            <p style={{ fontSize: 12, color: COLORS.text.secondary, margin: '2px 0 0' }}>
              Comparison of actual ground truth observations against model forecasts
            </p>
          </div>
          {forecastData?.total_test_predictions && (
            <span style={{ fontSize: 12, color: COLORS.text.muted, fontFamily: "'Space Mono', monospace" }}>
              Showing {chartData.length} of {forecastData.total_test_predictions} test observations
            </span>
          )}
        </div>


        {forecastLoading ? (
          <div style={{ height: 320, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', color: COLORS.text.secondary }}>
            <Activity size={24} style={{ color: THEME.accent.primaryLight, marginBottom: 8 }} />
            <div>Executing model inference & computing predictions...</div>
          </div>
        ) : chartData.length > 0 ? (
          <ResponsiveContainer width="100%" height={340}>
            <LineChart data={chartData} margin={{ top: 10, right: 20, left: 10, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={COLORS.bg.border} opacity={0.6} />
              <XAxis
                dataKey="timestamp"
                tick={{ fill: COLORS.text.muted, fontSize: 11 }}
                interval="preserveStartEnd"
                minTickGap={20}
              />
              <YAxis tick={{ fill: COLORS.text.muted, fontSize: 11 }} domain={['auto', 'auto']} />
              <Tooltip
                contentStyle={customTooltipStyle}
                formatter={(val, name, entry) => {
                  if (name === 'Actual Ground Truth' || name === 'Predicted Forecast') {
                    return [formatNumber(val), name];
                  }
                  return [formatNumber(val), name];
                }}
                labelFormatter={(label, payload) => {
                  const pt = payload && payload[0]?.payload;
                  if (pt && pt.absError !== null) {
                    return `${label} (Abs Error: ${formatNumber(pt.absError)})`;
                  }
                  return label;
                }}
              />
              <Legend wrapperStyle={{ fontSize: 13, color: COLORS.text.secondary, paddingTop: 10 }} />
              <Line
                type="monotone"
                dataKey="actual"
                name="Actual Ground Truth"
                stroke={COLORS.primary}
                strokeWidth={2.5}
                dot={false}
                activeDot={{ r: 5 }}
              />
              <Line
                type="monotone"
                dataKey="predicted"
                name="Predicted Forecast"
                stroke={COLORS.accent}
                strokeWidth={2.5}
                strokeDasharray="4 4"
                dot={false}
                activeDot={{ r: 5 }}
              />
            </LineChart>
          </ResponsiveContainer>
        ) : (
          <div style={{ height: 260, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', color: COLORS.text.muted }}>
            <BarChart2 size={24} style={{ color: THEME.text.muted, marginBottom: 8 }} />
            <div>Select a domain and forecasting model, then run a forecast to view model performance and predictions.</div>
          </div>
        )}
      </div>
        </div>
      )}

          {/* ─── TAB 2: MODEL COMPARISON ─── */}
      {workspaceSubView === "comparison" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 24 }}>
          {/* ─── 6. Model Comparison & Validation Benchmark ─── */}
      <div style={{ background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 16, padding: 24 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16, flexWrap: 'wrap', gap: 10 }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <h3 style={{ fontSize: 16, fontWeight: 700, color: COLORS.text.primary, margin: 0 }}>
                Validation-Driven Model Benchmark
              </h3>
              <span style={{ background: `${COLORS.success}22`, color: COLORS.success, border: `1px solid ${COLORS.success}44`, borderRadius: 6, padding: '2px 8px', fontSize: 10, fontWeight: 700 }}>
                Selected on Validation Set
              </span>
              {compareData?.benchmark_execution && (
                <span
                  style={{
                    background: compareData.benchmark_execution.reused ? `${COLORS.primary}22` : `${COLORS.warning}22`,
                    color: compareData.benchmark_execution.reused ? COLORS.primary : COLORS.warning,
                    border: `1px solid ${compareData.benchmark_execution.reused ? COLORS.primary : COLORS.warning}44`,
                    borderRadius: 6,
                    padding: '2px 8px',
                    fontSize: 10,
                    fontWeight: 700,
                    fontFamily: "'Space Mono', monospace",
                  }}
                >
                  {compareData.benchmark_execution.reused ? 'Benchmark Reused' : 'Benchmark Computed'} ({compareData.benchmark_execution.execution_time_ms} ms)
                </span>
              )}
            </div>
            <p style={{ fontSize: 12, color: COLORS.text.secondary, margin: '4px 0 0' }}>
              Model recommendation is determined strictly by validation performance to ensure unbiased evaluation.
            </p>
          </div>
          <button
            onClick={() => handleCompareModels(true)}
            disabled={compareLoading}
            style={{
              background: COLORS.bg.dark,
              border: `1px solid ${COLORS.bg.border}`,
              color: COLORS.primary,
              borderRadius: 8,
              padding: '6px 14px',
              fontSize: 12,
              fontWeight: 600,
              cursor: compareLoading ? 'not-allowed' : 'pointer',
            }}
          >
            {compareLoading ? 'Benchmarking...' : 'Refresh Benchmark'}
          </button>
        </div>

        {compareError && (
          <div style={{ color: COLORS.accent, fontSize: 13, marginBottom: 12 }}><span style={{ display: 'flex', alignItems: 'center', gap: 6 }}><AlertCircle size={14} /><span>{compareError}</span></span></div>
        )}

        {compareData?.ranking ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
            {/* Validation RMSE Bar Chart */}
            <div style={{ background: COLORS.bg.dark, borderRadius: 12, padding: '16px 20px', border: `1px solid ${COLORS.bg.border}` }}>
              <div style={{ fontSize: 13, fontWeight: 700, color: COLORS.text.primary, marginBottom: 2 }}>
                Validation RMSE by Candidate Model (Lower is Better)
              </div>
              <div style={{ fontSize: 11, color: COLORS.text.muted, marginBottom: 12 }}>
                Validation split RMSE used for adaptive model selection
              </div>
              <ResponsiveContainer width="100%" height={180}>
                <BarChart data={compareData.ranking} margin={{ top: 10, right: 20, left: 10, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={COLORS.bg.border} />
                  <XAxis dataKey="model" tick={{ fill: COLORS.text.primary, fontSize: 11 }} tickFormatter={(m) => m.replace('_', ' ').toUpperCase()} />
                  <YAxis tick={{ fill: COLORS.text.muted, fontSize: 11 }} />
                  <Tooltip contentStyle={customTooltipStyle} formatter={(val) => [formatNumber(val), 'Val RMSE']} />
                  <Bar dataKey="validation_metrics.rmse" name="Val RMSE" radius={[4, 4, 0, 0]}>
                    {compareData.ranking.map((entry) => (
                      <Cell
                        key={entry.model}
                        fill={entry.model === compareData.recommended_model ? COLORS.primary : COLORS.secondary}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            {/* Ranking Table */}
            <div style={{ overflowX: 'auto' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: 13 }}>
                <thead>
                  <tr style={{ borderBottom: `1px solid ${COLORS.bg.border}`, color: COLORS.text.muted }}>
                    <th style={{ padding: '10px 12px' }}>Rank</th>
                    <th style={{ padding: '10px 12px' }}>Model</th>
                    <th style={{ padding: '10px 12px' }}>Val RMSE</th>
                    <th style={{ padding: '10px 12px' }}>Val MAE</th>
                    <th style={{ padding: '10px 12px' }}>Val MAPE</th>
                    <th style={{ padding: '10px 12px' }}>Val R²</th>
                    <th style={{ padding: '10px 12px' }}>Test RMSE</th>
                  </tr>
                </thead>
                <tbody>
                  {compareData.ranking.map((row) => {
                    const isRec = row.model === compareData.recommended_model;
                    return (
                      <tr
                        key={row.model}
                        style={{
                          borderBottom: `1px solid ${COLORS.bg.border}33`,
                          background: isRec ? `${COLORS.primary}12` : 'transparent',
                        }}
                      >
                        <td style={{ padding: '12px', fontWeight: 700, color: isRec ? COLORS.primary : COLORS.text.primary }}>
                          #{row.rank}
                        </td>
                        <td style={{ padding: '12px', fontWeight: 600, color: COLORS.text.primary, textTransform: 'capitalize' }}>
                          {row.model.replace('_', ' ')}
                          {isRec && (
                            <span
                              style={{
                                marginLeft: 8,
                                background: `${COLORS.success}22`,
                                color: COLORS.success,
                                border: `1px solid ${COLORS.success}44`,
                                borderRadius: 6,
                                padding: '2px 8px',
                                fontSize: 10,
                                fontWeight: 700,
                              }}
                            >
                              RECOMMENDED WINNER
                            </span>
                          )}
                        </td>
                        <td style={{ padding: '12px', fontFamily: "'Space Mono', monospace", color: COLORS.text.primary, fontWeight: 700 }}>
                          {formatNumber(row.validation_metrics?.rmse)}
                        </td>
                        <td style={{ padding: '12px', fontFamily: "'Space Mono', monospace", color: COLORS.text.secondary }}>
                          {formatNumber(row.validation_metrics?.mae)}
                        </td>
                        <td style={{ padding: '12px', fontFamily: "'Space Mono', monospace", color: COLORS.text.secondary }}>
                          {formatMape(row.validation_metrics?.mape)}
                        </td>
                        <td style={{ padding: '12px', fontFamily: "'Space Mono', monospace", color: COLORS.text.secondary }}>
                          {formatNumber(row.validation_metrics?.r2, 3)}
                        </td>
                        <td style={{ padding: '12px', fontFamily: "'Space Mono', monospace", color: COLORS.text.muted }}>
                          {formatNumber(row.test_metrics?.rmse)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <div style={{ padding: '20px 0', color: COLORS.text.muted, fontSize: 13 }}>
            Click "Compare Models" above to run validation benchmark across all candidate models for {domain}.
          </div>
        )}
      </div>
        </div>
      )}

          {/* ─── TAB 3: FUTURE HORIZON ─── */}
      {workspaceSubView === "future" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 24 }}>
          {/* ─── 5b. Future Forecast (no actual values) ─── */}
      <div style={{ background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 16, padding: 24 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 16, flexWrap: 'wrap', gap: 12 }}>
          <div>
            <h3 style={{ fontSize: 16, fontWeight: 700, color: COLORS.text.primary, margin: 0 }}>
              Future Forecast
            </h3>
            <p style={{ fontSize: 12, color: COLORS.text.secondary, margin: '4px 0 0', maxWidth: 720 }}>
              Projected demand beyond the last recorded historical timestamp.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
            <button
              type="button"
              onClick={() => handleExport('future', 'csv')}
              disabled={!futureData}
              style={{
                background: COLORS.bg.dark,
                border: `1px solid ${COLORS.bg.border}`,
                color: futureData ? COLORS.text.primary : COLORS.text.muted,
                borderRadius: 8,
                padding: '6px 12px',
                fontSize: 12,
                fontWeight: 700,
                cursor: futureData ? 'pointer' : 'not-allowed',
              }}
            >
              Export CSV
            </button>
            <button
              type="button"
              onClick={() => handleExport('future', 'json')}
              disabled={!futureData}
              style={{
                background: COLORS.bg.dark,
                border: `1px solid ${COLORS.bg.border}`,
                color: futureData ? COLORS.primary : COLORS.text.muted,
                borderRadius: 8,
                padding: '6px 12px',
                fontSize: 12,
                fontWeight: 700,
                cursor: futureData ? 'pointer' : 'not-allowed',
              }}
            >
              Export JSON
            </button>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12, marginBottom: 16 }}>
          <div>
            <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: COLORS.text.secondary, marginBottom: 6, textTransform: 'uppercase' }}>
              Future Model
            </label>
            <select
              value={futureModel}
              onChange={(e) => {
                setFutureModel(e.target.value);
                setFutureData(null);
                setFutureError(null);
              }}
              style={{
                width: '100%',
                background: COLORS.bg.dark,
                border: `1px solid ${COLORS.bg.border}`,
                borderRadius: 10,
                padding: '10px 12px',
                color: COLORS.text.primary,
                fontSize: 13,
                fontWeight: 600,
                outline: 'none',
              }}
            >
              <option value="random_forest">Random Forest (Tree Ensemble)</option>
              <option value="xgboost">XGBoost (Gradient Boosted Trees)</option>
              <option value="trend_xgboost">Trend XGBoost (Piecewise Trend)</option>
              <option value="arima">ARIMA (Time Series)</option>
              <option value="sarima">SARIMA (Seasonal Time Series)</option>
              <option value="hybrid">Hybrid Ensemble (Validation-Weighted)</option>
              <option value="lstm">LSTM (PyTorch Deep Sequence)</option>
              <option value="cnn_lstm">CNN-LSTM (Deep Hybrid Sequence)</option>
            </select>
          </div>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
              <label style={{ fontSize: 11, fontWeight: 700, color: COLORS.text.secondary, textTransform: 'uppercase' }}>
                Forecast Horizon
              </label>
              <span style={{ fontSize: 11, color: COLORS.text.muted }}>
                {horizonStepLabel(
                  futureData?.frequency
                    || forecastData?.dataset_context?.frequency
                    || datasetProfile?.temporal_frequency
                    || uploadProcess?.detected_frequency,
                  domain,
                )}
              </span>
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
              {(() => {
                const activeFreq =
                  futureData?.frequency
                  || forecastData?.dataset_context?.frequency
                  || datasetProfile?.temporal_frequency
                  || uploadProcess?.detected_frequency
                  || (domain === 'electricity' ? 'h' : 'D');
                const presets = FREQUENCY_HORIZON_PRESETS[activeFreq] || FUTURE_HORIZON_PRESETS[domain] || [7];
                return presets.map((h) => {
                  const label = formatHorizonPresetLabel(h, activeFreq);
                  const isSelected = futureHorizon === h && !customHorizonInput;
                  return (
                    <button
                      key={h}
                      onClick={() => {
                        setFutureHorizon(h);
                        setCustomHorizonInput('');
                      }}
                      style={{
                        padding: '8px 12px',
                        borderRadius: 8,
                        border: `1px solid ${isSelected ? COLORS.primary : COLORS.bg.border}`,
                        background: isSelected ? `${COLORS.primary}22` : COLORS.bg.dark,
                        color: isSelected ? COLORS.primary : COLORS.text.secondary,
                        cursor: 'pointer',
                        fontSize: 12,
                        fontWeight: 700,
                      }}
                    >
                      {label}
                    </button>
                  );
                });
              })()}
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <input
                  type="number"
                  min="1"
                  max={domain === 'electricity' ? 2160 : 90}
                  placeholder="Custom"
                  value={customHorizonInput}
                  onChange={(e) => {
                    const val = e.target.value;
                    setCustomHorizonInput(val);
                    const parsed = parseInt(val, 10);
                    if (!isNaN(parsed) && parsed > 0) {
                      setFutureHorizon(parsed);
                    }
                  }}
                  style={{
                    width: 72,
                    padding: '8px 10px',
                    borderRadius: 8,
                    border: `1px solid ${Boolean(customHorizonInput) ? COLORS.primary : COLORS.bg.border}`,
                    background: COLORS.bg.dark,
                    color: COLORS.text.primary,
                    fontSize: 12,
                    fontWeight: 600,
                    outline: 'none',
                  }}
                />
                <span style={{ fontSize: 11, color: COLORS.text.muted, fontWeight: 600 }}>
                  {domain === 'electricity' ? 'hours' : 'days'}
                </span>
              </div>
            </div>
          </div>
          <div style={{ display: 'flex', alignItems: 'flex-end' }}>
            <button
              onClick={handleRunFutureForecast}
              disabled={futureLoading || !isFutureModelSupported || !forecastReadiness.canForecast}
              title={!forecastReadiness.canForecast ? forecastReadiness.blockingReason : undefined}
              style={{
                width: '100%',
                background: futureLoading || !isFutureModelSupported || !forecastReadiness.canForecast
                  ? COLORS.bg.border
                  : THEME.semantic.warning,
                color: '#fff',
                border: 'none',
                borderRadius: 10,
                padding: '12px 18px',
                fontSize: 14,
                fontWeight: 700,
                cursor: futureLoading || !isFutureModelSupported || !forecastReadiness.canForecast ? 'not-allowed' : 'pointer',
              }}
            >
              {futureLoading ? 'Generating Future Forecast...' : 'Run Future Forecast'}
            </button>
          </div>
        </div>

        {!isFutureModelSupported && (() => {
          const labelMap = {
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
          const modelLabel = labelMap[String(futureModel || '').toLowerCase()] || String(futureModel || '').toUpperCase().replace(/_/g, ' ');
          return (
            <div
              role="status"
              style={{
                background: `${COLORS.warning}15`,
                border: `1px solid ${COLORS.warning}44`,
                borderRadius: 10,
                padding: '12px 14px',
                color: COLORS.warning,
                fontSize: 13,
                marginBottom: 12,
                display: 'flex',
                alignItems: 'flex-start',
                gap: 8,
              }}
            >
              <Info size={15} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <div style={{ fontWeight: 700, marginBottom: 2 }}>
                  Future Forecast Not Available
                </div>
                <div style={{ color: COLORS.text.primary, lineHeight: 1.45 }}>
                  {`Future forecasting is not supported for the selected ${modelLabel} model. Please select a supported forecasting model to generate future predictions.`}
                </div>
              </div>
            </div>
          );
        })()}

        {isFutureModelSupported && (() => {
          const activeFreq =
            futureData?.frequency
            || forecastData?.dataset_context?.frequency
            || datasetProfile?.temporal_frequency
            || uploadProcess?.detected_frequency
            || (domain === 'electricity' ? 'h' : 'D');
          const hNum = Number(futureHorizon);
          const longThresholdByFreq = {
            '15min': 288,
            '30min': 144,
            h: 168,
            hourly: 168,
            D: 30,
            daily: 30,
            W: 12,
            weekly: 12,
            MS: 12,
            monthly: 12,
          };
          const threshold = longThresholdByFreq[activeFreq] ?? (domain === 'electricity' ? 168 : 30);
          if (!Number.isFinite(hNum) || hNum < threshold) return null;
          return (
            <div
              role="status"
              style={{
                background: `${COLORS.warning}15`,
                border: `1px solid ${COLORS.warning}44`,
                borderRadius: 10,
                padding: '10px 14px',
                color: COLORS.warning,
                fontSize: 13,
                marginBottom: 12,
                display: 'flex',
                alignItems: 'flex-start',
                gap: 8,
              }}
            >
              <Info size={15} style={{ flexShrink: 0, marginTop: 2 }} />
              <div style={{ color: COLORS.text.primary, lineHeight: 1.45 }}>
                Longer forecast horizons may require additional processing time, especially when a cached forecast is unavailable.
              </div>
            </div>
          );
        })()}

        {futureError && (() => {
          const lowerErr = String(futureError).toLowerCase();
          const isUnsupportedFuture =
            lowerErr.includes('future forecasting is not currently supported') ||
            lowerErr.includes('future forecasting is not supported') ||
            lowerErr.includes('restricted to horizon <=');
          if (isUnsupportedFuture) {
            const labelMap = {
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
            const modelLabel = labelMap[String(futureModel || '').toLowerCase()] || String(futureModel || '').toUpperCase().replace(/_/g, ' ');
            const supportedList = (FUTURE_SUPPORTED_MODELS[domain] || []).map((k) => labelMap[k] || k).join(', ');
            const isHorizonCap = lowerErr.includes('restricted to horizon <=');
            return (
              <div
                role="status"
                style={{
                  background: `${COLORS.warning}15`,
                  border: `1px solid ${COLORS.warning}44`,
                  borderRadius: 10,
                  padding: '12px 14px',
                  color: COLORS.warning,
                  fontSize: 13,
                  marginBottom: 12,
                  display: 'flex',
                  alignItems: 'flex-start',
                  gap: 8,
                }}
              >
                <Info size={15} style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <div style={{ fontWeight: 700, marginBottom: 2 }}>
                    Future Forecast Not Available
                  </div>
                  <div style={{ color: COLORS.text.primary, lineHeight: 1.45 }}>
                    {isHorizonCap
                      ? String(futureError).replace(/^HTTP\s+\d+\s+—\s+/i, '')
                      : `Future forecasting is not supported for the selected ${modelLabel} model. Please select a supported forecasting model to generate future predictions.`}
                  </div>
                </div>
              </div>
            );
          }
          return (
            <div style={{ background: `${COLORS.accent}18`, border: `1px solid ${COLORS.accent}44`, borderRadius: 10, padding: '12px 14px', color: COLORS.accent, fontSize: 13, marginBottom: 12 }}>
              <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}><AlertCircle size={14} /><span>{futureError}</span></span>
            </div>
          );
        })()}

        {futureLoading && !futureData && (
          <div style={{ fontSize: 12, color: COLORS.text.secondary, marginBottom: 12 }}>
            Selected Model: <strong style={{ color: COLORS.text.primary, textTransform: 'capitalize' }}>{String(futureModel || '').replace(/_/g, ' ')}</strong>
            {' · '}Forecast Horizon: <strong style={{ color: COLORS.text.primary }}>{futureHorizon} {domain === 'electricity' ? 'hours' : 'days'}</strong>
            {' · '}Status: <strong style={{ color: THEME.semantic.warning }}>Running…</strong>
          </div>
        )}

        {futureData && (
          <div style={{ fontSize: 12, color: COLORS.text.secondary, marginBottom: 12 }}>
            Forecast Horizon: <strong style={{ color: COLORS.text.primary }}>{futureData.horizon}</strong>
            {' · '}Last Recorded Date: <strong style={{ color: COLORS.text.primary }}>{formatTimestamp(futureData.last_historical_timestamp)}</strong>
            {' · '}Forecast Initialization: <strong style={{ color: COLORS.text.primary }}>{futureData.exogenous_policy}</strong>
            {futureData.artifact?.source && (
              <>
                {' · '}Model Status: <strong style={{ color: COLORS.primary }}>{formatFutureModelStatus(futureData.model || futureModel, futureData.artifact)}</strong>
              </>
            )}
          </div>
        )}

        {futureLoading ? (
          <div style={{ height: 280, display: 'flex', alignItems: 'center', justifyContent: 'center', color: COLORS.text.secondary }}>
            Generating recursive future predictions...
          </div>
        ) : futureChartData.length > 0 ? (
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
              <div style={{ display: 'flex', gap: 16, alignItems: 'center', fontSize: 12 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <div style={{ width: 14, height: 3, background: COLORS.primary, borderRadius: 2 }} />
                  <span style={{ color: COLORS.text.secondary }}>
                    Historical Demand (Last {sliceFutureHistoricalTail(futureData?.historical_tail || [], futureData?.horizon ?? futureHorizon).length} obs)
                  </span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <div style={{ width: 14, height: 3, background: COLORS.warning, borderRadius: 2 }} />
                  <span style={{ color: COLORS.text.primary, fontWeight: 600 }}>Future Forecast ({futureData?.horizon || futureHorizon} steps)</span>
                </div>
              </div>
              {futureData?.last_historical_timestamp && (
                <div style={{ fontSize: 11, color: COLORS.text.muted }}>
                  Historical–Forecast Boundary: <strong style={{ color: COLORS.text.secondary }}>{formatTimestamp(futureData.last_historical_timestamp)}</strong>
                </div>
              )}
            </div>
            <ResponsiveContainer width="100%" height={320}>
              <LineChart data={futureChartData} margin={{ top: 15, right: 25, left: 10, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={COLORS.bg.border} opacity={0.6} />
                <XAxis dataKey="timestamp" tick={{ fill: COLORS.text.muted, fontSize: 11 }} interval="preserveStartEnd" minTickGap={25} />
                <YAxis tick={{ fill: COLORS.text.muted, fontSize: 11 }} domain={['auto', 'auto']} />
                <Tooltip
                  contentStyle={customTooltipStyle}
                  formatter={(val, name) => [formatNumber(val), name === 'Historical Demand' ? 'Historical Demand' : 'Future Projected']}
                />
                <Legend wrapperStyle={{ fontSize: 13, color: COLORS.text.secondary, paddingTop: 10 }} />
                {futureData?.last_historical_timestamp && (
                  <ReferenceLine
                    x={formatTimestamp(futureData.last_historical_timestamp)}
                    stroke={THEME.semantic.warning}
                    strokeDasharray="4 4"
                    strokeWidth={1.5}
                    label={{
                      value: 'Forecast Horizon Start',
                      fill: COLORS.text.muted,
                      fontSize: 11,
                      position: 'top',
                    }}
                  />
                )}
                <Line
                  type="monotone"
                  dataKey="actual"
                  name="Historical Demand"
                  stroke={COLORS.primary}
                  strokeWidth={2}
                  dot={{ r: 2 }}
                  activeDot={{ r: 4 }}
                  connectNulls={false}
                />
                <Line
                  type="monotone"
                  dataKey="predicted"
                  name="Future Projected"
                  stroke={COLORS.warning}
                  strokeWidth={2.5}
                  strokeDasharray="5 5"
                  dot={{ r: 3 }}
                  activeDot={{ r: 5 }}
                  connectNulls={true}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div style={{ height: 180, display: 'flex', alignItems: 'center', justifyContent: 'center', color: COLORS.text.muted, fontSize: 13 }}>
            Select a supported model and horizon, then run a future forecast.
          </div>
        )}
      </div>
        </div>
      )}

          {/* ─── TAB 4: EXPLAINABILITY (XAI) ─── */}
      {workspaceSubView === "xai" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 24 }}>
          <XaiPanel
            domain={domain}
            model={forecastData?.model || model}
            datasetId={selectedDatasetId}
            datasetName={datasetsList.find((d) => d.dataset_id === selectedDatasetId)?.filename || selectedDatasetId}
            datasetHash={forecastData?.dataset_context?.dataset_hash}
            target={selectedTargetOverride || forecastData?.target || (domain === 'electricity' ? 'demand_mw' : 'sales')}
            location={selectedLocation || undefined}
            geoFilters={geoFilters}
            featuresDir={getActiveFeaturesDir()}
            semanticMappings={datasetProfile?.semantic_mappings || null}
            metrics={forecastData?.metrics || null}
            initialGlobalData={explainData}
            autoLoad={false}
            onDemandHint={
              domain === 'electricity'
                ? 'Click "Compute Detailed SHAP" above to run full Tree SHAP attribution on demand for Electricity.'
                : 'Click "Compute SHAP Global" above or switch tabs to inspect local SHAP waterfalls, LIME, or SHAP vs LIME.'
            }
            title={`Top Forecast Drivers (${explainData?.is_native ? 'Model Feature Importance' : 'Explainable AI'})`}
            onGlobalDataLoaded={(res) => setExplainData(res)}
            accessToken={accessToken}
          />
        </div>
      )}
        </div>
      )}

      {/* ─── 2. DATASETS (INTEGRATED DATASET MANAGEMENT) ─── */}
      {primaryTab === 'datasets' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20, fontFamily: THEME.font.sans }}>
          {/* Dataset Management & Registry Header */}
          <div style={{ background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 16, padding: 24 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 16 }}>
              <div>
                <h2 style={{ fontSize: 20, fontWeight: 800, color: COLORS.text.primary, margin: 0 }}>
                  Dataset Lifecycle &amp; Registry
                </h2>
                <p style={{ fontSize: 13, color: COLORS.text.secondary, margin: '4px 0 0' }}>
                  Inspect, preview, profile, and manage forecasting datasets across Retail and Electricity domains.
                </p>
              </div>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                <span style={{ fontSize: 12, color: COLORS.text.muted, fontWeight: 700, textTransform: 'uppercase' }}>Filter:</span>
                {[
                  { id: 'all', label: 'All Datasets' },
                  { id: 'retail', label: 'Retail' },
                  { id: 'electricity', label: 'Electricity' },
                ].map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setRegistryDomainFilter(f.id)}
                    style={{
                      background: registryDomainFilter === f.id ? `${COLORS.primary}22` : COLORS.bg.dark,
                      border: `1px solid ${registryDomainFilter === f.id ? COLORS.primary : COLORS.bg.border}`,
                      color: registryDomainFilter === f.id ? COLORS.primary : COLORS.text.secondary,
                      borderRadius: 8,
                      padding: '6px 14px',
                      fontSize: 12,
                      fontWeight: 700,
                      cursor: 'pointer',
                    }}
                  >
                    {f.label}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => loadDatasets(domain)}
                  disabled={datasetsLoading}
                  style={{
                    background: 'transparent',
                    border: `1px solid ${COLORS.bg.border}`,
                    color: COLORS.text.secondary,
                    borderRadius: 8,
                    padding: '6px 12px',
                    fontSize: 12,
                    fontWeight: 600,
                    cursor: datasetsLoading ? 'not-allowed' : 'pointer',
                  }}
                >
                  {datasetsLoading ? 'Refreshing...' : 'Refresh List'}
                </button>
              </div>
            </div>

            {deleteFeedback && (
              <div
                style={{
                  marginTop: 16,
                  padding: '10px 14px',
                  borderRadius: 8,
                  fontSize: 13,
                  fontWeight: 600,
                  background: deleteFeedback.type === 'success' ? `${COLORS.success}18` : `${COLORS.accent}18`,
                  border: `1px solid ${deleteFeedback.type === 'success' ? COLORS.success : COLORS.accent}44`,
                  color: deleteFeedback.type === 'success' ? COLORS.success : COLORS.accent,
                }}
              >
                {deleteFeedback.type === 'success' ? '' : ''}{deleteFeedback.message}
              </div>
            )}

            {/* Registry Table */}
            <div style={{ marginTop: 20, overflowX: 'auto' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
                <thead>
                  <tr style={{ color: COLORS.text.secondary, textAlign: 'left', borderBottom: `1px solid ${COLORS.bg.border}` }}>
                    <th style={{ padding: '10px 12px', fontWeight: 700 }}>Dataset Name</th>
                    <th style={{ padding: '10px 12px', fontWeight: 700 }}>Domain</th>
                    <th style={{ padding: '10px 12px', fontWeight: 700 }}>Source</th>
                    <th style={{ padding: '10px 12px', fontWeight: 700 }}>Rows × Cols</th>
                    <th style={{ padding: '10px 12px', fontWeight: 700 }}>Target Variable</th>
                    <th style={{ padding: '10px 12px', fontWeight: 700 }}>Features</th>
                    <th style={{ padding: '10px 12px', fontWeight: 700, textAlign: 'right' }}>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredRegistryDatasets.length === 0 ? (
                    <tr>
                      <td colSpan={7} style={{ padding: 24, textAlign: 'center', color: COLORS.text.muted }}>
                        No datasets found for the selected filter.
                      </td>
                    </tr>
                  ) : (
                    filteredRegistryDatasets.map((ds) => {
                      const available = isDatasetAvailable(ds);
                      const isCurrentActive = available && ds.dataset_id === selectedDatasetId;
                      const isPreviewing = ds.dataset_id === (previewDatasetId || selectedDatasetId);
                      return (
                        <tr
                          key={ds.dataset_id || ds.filename}
                          style={{
                            borderBottom: `1px solid ${COLORS.bg.border}33`,
                            background: !available
                              ? `${COLORS.accent}08`
                              : isCurrentActive
                                ? `${COLORS.primary}08`
                                : 'transparent',
                            opacity: available ? 1 : 0.78,
                          }}
                        >
                          <td style={{ padding: '12px', fontWeight: 700, color: COLORS.text.primary }}>
                            <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                                <Database size={15} style={{ color: !available ? COLORS.accent : (ds.is_demo ? THEME.text.muted : THEME.accent.primaryLight), flexShrink: 0 }} />
                                <span>{ds.filename}</span>
                                {!available ? (
                                  <span
                                    title={ds.unavailable_reason || 'Dataset file is missing or outside managed upload storage.'}
                                    style={{
                                      fontSize: 10,
                                      background: `${COLORS.accent}22`,
                                      color: COLORS.accent,
                                      border: `1px solid ${COLORS.accent}44`,
                                      padding: '1px 6px',
                                      borderRadius: 6,
                                      fontWeight: 700,
                                    }}
                                  >
                                    UNAVAILABLE
                                  </span>
                                ) : isCurrentActive && (
                                  <span
                                    style={{
                                      fontSize: 10,
                                      background: `${COLORS.primary}22`,
                                      color: COLORS.primary,
                                      border: `1px solid ${COLORS.primary}44`,
                                      padding: '1px 6px',
                                      borderRadius: 6,
                                      fontWeight: 700,
                                    }}
                                  >
                                    ACTIVE
                                  </span>
                                )}
                              </div>
                              {!available && (
                                <span style={{ fontSize: 11, fontWeight: 500, color: COLORS.accent, paddingLeft: 23 }}>
                                  File missing — please re-upload this dataset.
                                </span>
                              )}
                            </div>
                          </td>
                          <td style={{ padding: '12px' }}>
                            <span
                              style={{
                                background: ds.domain === 'electricity' ? `${COLORS.secondary}18` : `${COLORS.primary}18`,
                                color: ds.domain === 'electricity' ? COLORS.secondary : COLORS.primary,
                                border: `1px solid ${ds.domain === 'electricity' ? COLORS.secondary : COLORS.primary}33`,
                                borderRadius: 6,
                                padding: '2px 8px',
                                fontSize: 11,
                                fontWeight: 700,
                                textTransform: 'uppercase',
                              }}
                            >
                              {ds.domain}
                            </span>
                          </td>
                          <td style={{ padding: '12px' }}>
                            <span
                              style={{
                                color: ds.is_demo ? COLORS.text.muted : COLORS.success,
                                fontSize: 12,
                                fontWeight: 600,
                              }}
                            >
                              {ds.is_demo ? 'Demo Dataset' : 'User Upload'}
                            </span>
                          </td>
                          <td style={{ padding: '12px', fontFamily: "'Space Mono', monospace", color: COLORS.text.secondary }}>
                            {formatNumber(ds.row_count, 0)} {ds.column_count ? `× ${ds.column_count}` : ''}
                          </td>
                          <td style={{ padding: '12px', color: COLORS.success, fontWeight: 600 }}>
                            {ds.target_column || (ds.domain === 'retail' ? 'Sales' : 'Hourly Demand Met (in MW)')}
                          </td>
                          <td style={{ padding: '12px' }}>
                            <span
                              style={{
                                color: ds.features_ready ? COLORS.success : COLORS.warning,
                                fontSize: 12,
                                fontWeight: 700,
                              }}
                            >
                              {ds.features_ready ? 'Ready' : 'Pending'}
                            </span>
                          </td>
                          <td style={{ padding: '12px', textAlign: 'right' }}>
                            <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end', alignItems: 'center' }}>
                              <button
                                type="button"
                                onClick={() => handleSelectForWorkspace(ds.dataset_id, ds.domain)}
                                disabled={!available}
                                title={!available ? 'Dataset file is unavailable. Please re-upload this file.' : undefined}
                                style={{
                                  background: !available ? COLORS.bg.dark : (isCurrentActive ? THEME.semantic.successBg : THEME.accent.primary),
                                  color: !available ? COLORS.text.muted : (isCurrentActive ? COLORS.success : '#fff'),
                                  border: !available ? `1px solid ${COLORS.bg.border}` : (isCurrentActive ? `1px solid ${COLORS.success}44` : 'none'),
                                  borderRadius: 8,
                                  padding: '6px 12px',
                                  fontSize: 12,
                                  fontWeight: 700,
                                  cursor: !available ? 'not-allowed' : 'pointer',
                                  opacity: !available ? 0.6 : 1,
                                }}
                              >
                                {!available ? 'Unavailable' : (isCurrentActive ? 'Active in Workspace' : 'Open in Workspace')}
                              </button>
                              <button
                                type="button"
                                onClick={() => loadDatasetPreview(ds.dataset_id)}
                                disabled={!available || (previewLoading && previewDatasetId === ds.dataset_id)}
                                style={{
                                  background: isPreviewing ? `${COLORS.primary}22` : COLORS.bg.dark,
                                  border: `1px solid ${isPreviewing ? COLORS.primary : COLORS.bg.border}`,
                                  color: !available ? COLORS.text.muted : (isPreviewing ? COLORS.primary : COLORS.text.secondary),
                                  borderRadius: 8,
                                  padding: '6px 10px',
                                  fontSize: 12,
                                  fontWeight: 600,
                                  cursor: !available ? 'not-allowed' : 'pointer',
                                  opacity: !available ? 0.6 : 1,
                                }}
                              >
                                {previewLoading && previewDatasetId === ds.dataset_id ? 'Loading...' : 'Preview'}
                              </button>
                              {!ds.is_demo && canManageDatasets && (
                                <button
                                  type="button"
                                  onClick={() => handleDeleteDataset(ds.dataset_id, ds.filename)}
                                  disabled={deleteLoadingId === ds.dataset_id}
                                  title="Delete this uploaded dataset"
                                  style={{
                                    background: 'transparent',
                                    border: `1px solid ${COLORS.accent}44`,
                                    color: COLORS.accent,
                                    borderRadius: 8,
                                    padding: '6px 10px',
                                    fontSize: 12,
                                    fontWeight: 600,
                                    cursor: deleteLoadingId === ds.dataset_id ? 'not-allowed' : 'pointer',
                                  }}
                                >
                                  {deleteLoadingId === ds.dataset_id ? 'Deleting...' : 'Delete'}
                                </button>
                              )}
                            </div>
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* Live Dataset Record Preview */}
          <div style={{ background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 16, padding: 24 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16, flexWrap: 'wrap', gap: 12 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <Eye size={18} style={{ color: THEME.accent.primaryLight }} />
                <div>
                  <h3 style={{ fontSize: 16, fontWeight: 700, color: COLORS.text.primary, margin: 0 }}>
                    Live Dataset Record Preview
                  </h3>
                  <p style={{ fontSize: 12, color: COLORS.text.secondary, margin: '2px 0 0' }}>
                    Real record inspection showing schema types, actual values, and column structure.
                  </p>
                </div>
              </div>
              {previewData && (
                <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
                  <span style={{ fontSize: 12, color: COLORS.text.secondary }}>
                    Viewing: <strong style={{ color: COLORS.text.primary }}>{previewData.filename || 'Dataset'}</strong>
                  </span>
                  <span style={{ fontSize: 12, color: COLORS.text.muted }}>
                    ({formatNumber(previewData.row_count, 0)} total rows · {previewData.columns?.length || 0} columns)
                  </span>
                </div>
              )}
            </div>

            {previewLoading ? (
              <div style={{ padding: 24, textAlign: 'center', color: COLORS.text.muted, fontSize: 14 }}>
                Loading record preview from server...
              </div>
            ) : previewError ? (
              <div style={{ padding: 16, background: `${COLORS.accent}18`, border: `1px solid ${COLORS.accent}44`, borderRadius: 10, color: COLORS.accent, fontSize: 13 }}>
                {previewError}
              </div>
            ) : previewData?.preview && previewData.preview.length > 0 ? (
              <div style={{ overflowX: 'auto', border: `1px solid ${COLORS.bg.border}`, borderRadius: 10 }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                  <thead>
                    <tr style={{ background: COLORS.bg.dark, borderBottom: `1px solid ${COLORS.bg.border}` }}>
                      <th style={{ padding: '8px 10px', color: COLORS.text.muted, textAlign: 'center', width: 40 }}>#</th>
                      {previewData.columns.map((col) => (
                        <th key={col} style={{ padding: '8px 12px', textAlign: 'left', color: COLORS.text.primary, fontWeight: 700 }}>
                          <div>{col}</div>
                          <div style={{ fontSize: 10, color: COLORS.primary, fontWeight: 400, textTransform: 'lowercase' }}>
                            {col.toLowerCase().includes('date') || col.toLowerCase().includes('year') || col.toLowerCase().includes('time')
                              ? 'datetime'
                              : typeof previewData.preview[0]?.[col] === 'number'
                              ? 'numeric'
                              : 'string'}
                          </div>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {previewData.preview.map((row, idx) => (
                      <tr key={idx} style={{ borderBottom: `1px solid ${COLORS.bg.border}22`, background: idx % 2 === 1 ? `${COLORS.bg.dark}80` : 'transparent' }}>
                        <td style={{ padding: '8px 10px', color: COLORS.text.muted, textAlign: 'center', fontSize: 11 }}>{idx + 1}</td>
                        {previewData.columns.map((col) => {
                          const val = row[col];
                          const isNull = val === null || val === undefined || val === '';
                          return (
                            <td
                              key={col}
                              style={{
                                padding: '8px 12px',
                                color: isNull ? COLORS.text.muted : COLORS.text.secondary,
                                fontStyle: isNull ? 'italic' : 'normal',
                                fontFamily: typeof val === 'number' ? "'Space Mono', monospace" : 'inherit',
                              }}
                            >
                              {isNull ? 'null' : String(val)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div style={{ padding: 20, background: COLORS.bg.dark, borderRadius: 10, border: `1px solid ${COLORS.bg.border}`, color: COLORS.text.secondary, fontSize: 13, lineHeight: 1.6 }}>
                {previewData?.is_demo
                  ? 'Demo datasets stream pre-packaged time series directly into models. Select any uploaded dataset above or upload a CSV/Excel file to preview real rows.'
                  : 'Select "Preview" on any dataset in the table above to inspect its real rows, data types, and column headers.'}
              </div>
            )}
          </div>

          {/* Dataset Intelligence, Geography & Upload Cards */}
          {/* Dataset Intelligence Profile Card */}
        {selectedDatasetId && (
          <div
            style={{
              background: COLORS.bg.dark,
              border: `1px solid ${COLORS.bg.border}`,
              borderRadius: 12,
              padding: 16,
              marginTop: 4,
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, flexWrap: 'wrap', gap: 10 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Activity size={18} style={{ color: THEME.accent.primaryLight }} />
                <span style={{ fontSize: 14, fontWeight: 700, color: COLORS.text.primary }}>Dataset Intelligence</span>
                <span style={{ fontSize: 12, color: COLORS.text.muted }}>Automated schema inspection & suitability score</span>
              </div>
              {datasetProfile && (
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <span style={{ fontSize: 12, color: COLORS.text.secondary }}>Domain Fit:</span>
                  <span
                    style={{
                      background:
                        datasetProfile.confidence_label === 'High'
                          ? `${COLORS.success}22`
                          : datasetProfile.confidence_label === 'Medium'
                          ? `${COLORS.warning}22`
                          : `${COLORS.accent}22`,
                      color:
                        datasetProfile.confidence_label === 'High'
                          ? COLORS.success
                          : datasetProfile.confidence_label === 'Medium'
                          ? COLORS.warning
                          : COLORS.accent,
                      border: `1px solid ${
                        datasetProfile.confidence_label === 'High'
                          ? COLORS.success
                          : datasetProfile.confidence_label === 'Medium'
                          ? COLORS.warning
                          : COLORS.accent
                      }44`,
                      borderRadius: 6,
                      padding: '2px 8px',
                      fontSize: 11,
                      fontWeight: 700,
                      textTransform: 'uppercase',
                    }}
                  >
                    {domain} — {datasetProfile.confidence_label} ({Math.round(datasetProfile.confidence * 100)}%)
                  </span>
                </div>
              )}
            </div>

            {profileLoading ? (
              <div style={{ fontSize: 13, color: COLORS.text.muted, padding: '8px 0' }}>
                Analyzing dataset schema and profiling features...
              </div>
            ) : profileError ? (
              <div style={{ fontSize: 13, color: COLORS.accent, padding: '6px 0' }}>{profileError}</div>
            ) : datasetProfile ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                {/* Compact Data Quality & Readiness Summary Grid */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 10 }}>
                  <div style={{ background: COLORS.bg.card, padding: 10, borderRadius: 8, border: `1px solid ${COLORS.bg.border}` }}>
                    <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase' }}>Rows & Columns</div>
                    <div style={{ fontSize: 13, fontWeight: 700, color: COLORS.text.primary, marginTop: 2 }}>
                      {formatNumber(datasetProfile.row_count, 0)} rows × {datasetProfile.column_count} cols
                    </div>
                  </div>

                  <div style={{ background: COLORS.bg.card, padding: 10, borderRadius: 8, border: `1px solid ${COLORS.bg.border}` }}>
                    <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase' }}>Date Column</div>
                    <div style={{ fontSize: 13, fontWeight: 700, color: COLORS.primary, marginTop: 2 }}>
                      {datasetProfile.time_column || 'None Detected'}
                    </div>
                  </div>

                  <div style={{ background: COLORS.bg.card, padding: 10, borderRadius: 8, border: `1px solid ${COLORS.bg.border}` }}>
                    <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase' }}>Target Column</div>
                    {datasetProfile.target_candidates && datasetProfile.target_candidates.length > 1 ? (
                      <>
                        <select
                          value={selectedTargetOverride || datasetProfile.selected_target || ''}
                          onChange={(e) => {
                            const target = e.target.value;
                            recordConfirmedMapping(selectedDatasetId, { target });
                            loadDatasetProfile(selectedDatasetId, domain, target);
                          }}
                          style={{
                            width: '100%',
                            background: COLORS.bg.dark,
                            border: `1px solid ${datasetProfile.is_ambiguous_target && !confirmedMappings[selectedDatasetId]?.target ? COLORS.warning : COLORS.primary}`,
                            color: COLORS.success,
                            fontWeight: 700,
                            fontSize: 12,
                            borderRadius: 6,
                            padding: '2px 4px',
                            marginTop: 2,
                            outline: 'none',
                          }}
                        >
                          {datasetProfile.target_candidates.map((t) => (
                            <option key={t} value={t}>
                              {t}
                            </option>
                          ))}
                        </select>
                        {datasetProfile.is_ambiguous_target && !confirmedMappings[selectedDatasetId]?.target && (
                          <div style={{ fontSize: 10, color: COLORS.warning, marginTop: 4, fontWeight: 600 }}>
                            Select &amp; confirm target
                          </div>
                        )}
                      </>
                    ) : (
                      <div style={{ fontSize: 13, fontWeight: 700, color: COLORS.success, marginTop: 2 }}>
                        {datasetProfile.selected_target || 'None Detected'}
                      </div>
                    )}
                  </div>

                  {(() => {
                    const freqInfo = formatFrequencyAndChronology(
                      datasetProfile.temporal_frequency,
                      datasetProfile.is_chronological,
                      datasetProfile.data_quality_summary,
                    );
                    return (
                      <div style={{ background: COLORS.bg.card, padding: 10, borderRadius: 8, border: `1px solid ${COLORS.bg.border}` }}>
                        <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase' }}>Frequency &amp; Order</div>
                        <div style={{ fontSize: 13, fontWeight: 700, color: COLORS.text.primary, marginTop: 2 }}>
                          {freqInfo.label}
                        </div>
                        <div style={{ fontSize: 10, color: COLORS.text.muted, marginTop: 2 }}>
                          {freqInfo.chronologicalText}
                        </div>
                      </div>
                    );
                  })()}

                  <div style={{ background: COLORS.bg.card, padding: 10, borderRadius: 8, border: `1px solid ${COLORS.bg.border}` }}>
                    <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase' }}>Unique Timestamps</div>
                    <div style={{ fontSize: 13, fontWeight: 700, color: COLORS.text.primary, marginTop: 2 }}>
                      {formatNumber(datasetProfile.unique_timestamps || datasetProfile.suitability?.unique_timestamps || 0, 0)}
                    </div>
                  </div>

                  <div style={{ background: COLORS.bg.card, padding: 10, borderRadius: 8, border: `1px solid ${COLORS.bg.border}` }}>
                    <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase' }}>Duplicates Removed</div>
                    <div style={{ fontSize: 13, fontWeight: 700, color: COLORS.text.primary, marginTop: 2 }}>
                      {formatNumber(datasetProfile.duplicate_rows_removed || datasetProfile.duplicate_rows || 0, 0)}
                    </div>
                  </div>

                  <div style={{ background: COLORS.bg.card, padding: 10, borderRadius: 8, border: `1px solid ${COLORS.bg.border}` }}>
                    <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase' }}>Timestamps Handled</div>
                    <div style={{ fontSize: 13, fontWeight: 700, color: COLORS.text.primary, marginTop: 2 }}>
                      {formatNumber(datasetProfile.duplicate_timestamps_count || 0, 0)}
                    </div>
                  </div>

                  <div style={{ background: COLORS.bg.card, padding: 10, borderRadius: 8, border: `1px solid ${COLORS.bg.border}` }}>
                    <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase' }}>Missing Imputed</div>
                    <div style={{ fontSize: 13, fontWeight: 700, color: COLORS.text.primary, marginTop: 2 }}>
                      {formatNumber(datasetProfile.missing_values_handled || 0, 0)}
                    </div>
                  </div>

                  <div style={{ background: COLORS.bg.card, padding: 10, borderRadius: 8, border: `1px solid ${COLORS.bg.border}` }}>
                    <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase' }}>Excluded Features</div>
                    <div style={{ fontSize: 13, fontWeight: 700, color: COLORS.warning, marginTop: 2 }}>
                      {datasetProfile.excluded_features_count ?? datasetProfile.ignored_columns?.length ?? 0}
                    </div>
                  </div>

                  <div style={{ background: COLORS.bg.card, padding: 10, borderRadius: 8, border: `1px solid ${COLORS.bg.border}` }}>
                    <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase' }}>Forecast Features</div>
                    <div style={{ fontSize: 13, fontWeight: 700, color: COLORS.primary, marginTop: 2 }}>
                      {datasetProfile.final_forecasting_features_count ?? 0}
                    </div>
                  </div>

                  <div style={{ background: COLORS.bg.card, padding: 10, borderRadius: 8, border: `1px solid ${COLORS.bg.border}` }}>
                    <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase' }}>Suitability Status</div>
                    <div
                      style={{
                        fontSize: 12,
                        fontWeight: 700,
                        color:
                          (datasetProfile.suitability?.classification || (datasetProfile.suitable ? 'SUITABLE' : 'UNSUITABLE')) === 'SUITABLE'
                            ? COLORS.success
                            : (datasetProfile.suitability?.classification === 'SUITABLE_WITH_WARNINGS' ? COLORS.warning : COLORS.accent),
                        marginTop: 2,
                      }}
                    >
                      {datasetProfile.suitability?.status_label || (datasetProfile.suitable ? 'Fully Suitable' : 'Unsuitable')}
                    </div>
                  </div>
                </div>

                {/* Explanation & Warnings/Reasons */}
                <div style={{ background: COLORS.bg.card, borderRadius: 8, padding: 12, border: `1px solid ${COLORS.bg.border}`, fontSize: 12, color: COLORS.text.secondary, lineHeight: 1.5 }}>
                  <div style={{ fontWeight: 600, color: COLORS.text.primary, marginBottom: 4 }}>
                    {datasetProfile.explanation}
                  </div>
                  {datasetProfile.suitability?.warnings?.length > 0 && (
                    <div style={{ color: COLORS.warning, marginTop: 4 }}>
                      <strong>Warnings:</strong> {datasetProfile.suitability.warnings.join(' | ')}
                    </div>
                  )}
                  {datasetProfile.suitability?.reasons?.length > 0 && (
                    <div style={{ color: COLORS.accent, marginTop: 4 }}>
                      <strong>Unsuitability Reasons:</strong> {datasetProfile.suitability.reasons.join(' | ')}
                    </div>
                  )}
                  {Array.isArray(datasetProfile.actionable_hints) && datasetProfile.actionable_hints.length > 0 && (
                    <div style={{ color: THEME.accent.primaryLight, marginTop: 4 }}>
                      <strong>Recommended Actions:</strong> {datasetProfile.actionable_hints.join(' | ')}
                    </div>
                  )}
                  {(() => {
                    const roleItems = summarizeSemanticMappings(datasetProfile.semantic_mappings);
                    if (!roleItems.length) return null;
                    return (
                      <div style={{ marginTop: 8, paddingTop: 8, borderTop: `1px solid ${COLORS.bg.border}66` }}>
                        <div style={{ fontSize: 11, fontWeight: 700, color: COLORS.text.muted, textTransform: 'uppercase', marginBottom: 6 }}>
                          Detected Column Roles &amp; Governance
                        </div>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                          {roleItems.slice(0, 14).map((item) => {
                            const toneColor =
                              item.tone === 'success' ? COLORS.success
                                : item.tone === 'danger' ? COLORS.accent
                                : item.tone === 'warning' ? COLORS.warning
                                : item.tone === 'teal' ? '#2dd4bf'
                                : COLORS.primary;
                            return (
                              <span
                                key={item.column}
                                title={item.reason || `${item.roleLabel}${item.confidencePct !== null ? ` (${item.confidencePct}%)` : ''}`}
                                style={{
                                  display: 'inline-flex',
                                  alignItems: 'center',
                                  gap: 5,
                                  padding: '3px 8px',
                                  borderRadius: 6,
                                  fontSize: 11,
                                  background: `${toneColor}16`,
                                  border: `1px solid ${toneColor}44`,
                                  color: COLORS.text.primary,
                                }}
                              >
                                <span style={{ color: toneColor, fontWeight: 700 }}>{item.roleLabel}:</span>
                                <span>{item.column}</span>
                                {item.confidencePct !== null && (
                                  <span style={{ color: COLORS.text.muted, fontSize: 10 }}>({item.confidencePct}%)</span>
                                )}
                              </span>
                            );
                          })}
                          {roleItems.length > 14 && (
                            <span style={{ fontSize: 11, color: COLORS.text.muted, alignSelf: 'center' }}>
                              +{roleItems.length - 14} more columns
                            </span>
                          )}
                        </div>
                      </div>
                    );
                  })()}
                </div>
              </div>
            ) : null}


          </div>
        )}

        {/* Geographic Scope Card */}
        {selectedDatasetId && geoMeta && (
          <div
            style={{
              background: COLORS.bg.dark,
              border: `1px solid ${COLORS.bg.border}`,
              borderRadius: 12,
              padding: 16,
              marginTop: 4,
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, flexWrap: 'wrap', gap: 10 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Globe size={18} style={{ color: THEME.accent.primaryLight }} />
                <span style={{ fontSize: 14, fontWeight: 700, color: COLORS.text.primary }}>Geographic Scope</span>
                <span style={{ fontSize: 12, color: COLORS.text.muted }}>Cascading location filters</span>
              </div>
              {geoMeta.has_geography ? (
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  {geoMeta.unit && (
                    <span style={{ fontSize: 12, fontWeight: 700, color: COLORS.secondary, background: `${COLORS.secondary}18`, padding: '2px 8px', borderRadius: 6, border: `1px solid ${COLORS.secondary}44` }}>
                      {geoMeta.unit_label || (geoMeta.unit === 'Unspecified in source' ? 'Electricity Demand (unit unspecified)' : `Unit: ${geoMeta.unit}`)}
                    </span>
                  )}
                  {geoMeta.allow_aggregate === false && (
                    <span style={{ fontSize: 12, fontWeight: 700, color: COLORS.warning, background: `${COLORS.warning}18`, padding: '2px 8px', borderRadius: 6, border: `1px solid ${COLORS.warning}44` }} title={geoMeta.aggregation_disabled_reason}>
                      Aggregation Disabled: {geoMeta.aggregation_disabled_reason || 'Incompatible series'}
                    </span>
                  )}
                  {geoMeta.coverage_meta?.coverage_pct !== undefined && (
                    <span style={{ fontSize: 12, fontWeight: 700, color: COLORS.accent, background: `${COLORS.accent}18`, padding: '2px 8px', borderRadius: 6, border: `1px solid ${COLORS.accent}44` }}>
                      {geoMeta.coverage_meta.coverage_pct}% Coverage ({geoMeta.coverage_meta.included_count} series)
                    </span>
                  )}
                  {selectedLocation && (
                    <span style={{ fontSize: 12, fontWeight: 700, color: COLORS.success, background: `${COLORS.success}18`, padding: '2px 8px', borderRadius: 6, border: `1px solid ${COLORS.success}44` }}>
                      Active: {selectedLocation}
                    </span>
                  )}
                  <div style={{ fontSize: 12, fontWeight: 700, color: COLORS.primary, background: `${COLORS.primary}18`, padding: '2px 8px', borderRadius: 6, border: `1px solid ${COLORS.primary}44` }}>
                    {formatNumber(geoMeta.filtered_rows, 0)} records {selectedLocation ? `(${geoMeta.training_rows ?? (geoMeta.filtered_rows ? Math.floor(geoMeta.filtered_rows * 0.70) : 0)} training obs.)` : ''} / {formatNumber(geoMeta.total_rows, 0)} total
                  </div>
                </div>
              ) : (
                <div style={{ fontSize: 12, color: COLORS.text.secondary }}>
                  Geographic filtering is not applicable for this dataset.
                </div>
              )}
            </div>

            {geoMeta.has_geography ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 12, marginTop: 10 }}>
                {/* Direct / Quick Location Selector */}
                {geoMeta.available_locations?.length > 0 && (
                  <div style={{ background: COLORS.bg.card, borderRadius: 10, padding: 12, border: `1px solid ${COLORS.bg.border}` }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, flexWrap: 'wrap', gap: 6 }}>
                      <label style={{ fontSize: 11, fontWeight: 800, color: COLORS.primary, letterSpacing: '0.05em', textTransform: 'uppercase' }}>
                        SELECT SPECIFIC LOCATION
                      </label>
                      {selectedLocation && (
                        <button
                          type="button"
                          onClick={() => handleLocationChange({ country: '', state: '', district: '', region: '', city: '', location: '' }, '')}
                          style={{
                            background: 'transparent',
                            border: 'none',
                            color: COLORS.accent,
                            fontSize: 11,
                            fontWeight: 700,
                            cursor: 'pointer',
                            textDecoration: 'underline',
                          }}
                        >
                          {geoMeta.dataset_format === 'wide_multiseries' ? (geoMeta.allow_aggregate === false ? 'Clear Selection' : 'Reset to Aggregate') : 'Reset to All Geographies'}
                        </button>
                      )}
                    </div>
                    <select
                      value={selectedLocation || ''}
                      onChange={(e) => {
                        const loc = e.target.value;
                        if (!loc) {
                          handleLocationChange({ country: '', state: '', district: '', region: '', city: '', location: '' }, '');
                        } else {
                          handleLocationChange({ ...geoFilters, location: loc }, loc);
                        }
                      }}
                      style={{
                        width: '100%',
                        background: COLORS.bg.dark,
                        border: `1px solid ${selectedLocation ? COLORS.primary : COLORS.bg.border}`,
                        borderRadius: 8,
                        padding: '8px 12px',
                        color: COLORS.text.primary,
                        fontSize: 13,
                        fontWeight: 700,
                      }}
                    >
                      <option value="" disabled={geoMeta.allow_aggregate === false}>
                        {geoMeta.dataset_format === 'wide_multiseries'
                          ? (geoMeta.allow_aggregate === false
                              ? `Aggregate Disabled (${geoMeta.aggregation_disabled_reason || 'Incompatible series'})`
                              : (geoMeta.aggregate_label ? `-- ${geoMeta.aggregate_label} --` : '-- All (Aggregate) --'))
                          : '-- All Geographies (Global Dataset) --'}
                      </option>
                      {geoMeta.available_locations.map((loc) => (
                        <option key={loc} value={loc}>{loc}</option>
                      ))}
                    </select>
                  </div>
                )}

                {/* Dynamic Hierarchy Filters derived from dataset schema */}
                {geoMeta.hierarchy_levels && geoMeta.hierarchy_levels.length > 0 ? (
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))', gap: 10 }}>
                    {geoMeta.hierarchy_levels.map((lvl) => (
                      <div key={lvl.level_key}>
                        <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: COLORS.text.secondary, marginBottom: 4, textTransform: 'uppercase' }}>
                          {lvl.label}
                        </label>
                        <select
                          value={geoFilters[lvl.level_key] || ''}
                          onChange={(e) => {
                            const val = e.target.value;
                            const next = { ...geoFilters, [lvl.level_key]: val };
                            handleLocationChange(next, val || '');
                          }}
                          style={{
                            width: '100%',
                            background: COLORS.bg.card,
                            border: `1px solid ${COLORS.bg.border}`,
                            borderRadius: 8,
                            padding: '6px 10px',
                            color: COLORS.text.primary,
                            fontSize: 12,
                          }}
                        >
                          <option value="">All {lvl.label}s</option>
                          {lvl.values?.map((v) => (
                            <option key={v} value={v}>{v}</option>
                          ))}
                        </select>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))', gap: 10 }}>
                    {geoMeta.levels?.countries?.length > 0 && (
                      <div>
                        <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: COLORS.text.secondary, marginBottom: 4 }}>COUNTRY</label>
                        <select
                          value={geoFilters.country || ''}
                          onChange={(e) => {
                            const val = e.target.value;
                            const next = { country: val, state: '', district: '', region: '', city: '', location: '' };
                            handleLocationChange(next, val);
                          }}
                          style={{ width: '100%', background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 8, padding: '6px 10px', color: COLORS.text.primary, fontSize: 12 }}
                        >
                          <option value="">All Countries</option>
                          {geoMeta.levels.countries.map((c) => (<option key={c} value={c}>{c}</option>))}
                        </select>
                      </div>
                    )}
                    {geoMeta.levels?.states?.length > 0 && (
                      <div>
                        <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: COLORS.text.secondary, marginBottom: 4 }}>STATE</label>
                        <select
                          value={geoFilters.state || ''}
                          onChange={(e) => {
                            const val = e.target.value;
                            const next = { ...geoFilters, state: val, district: '', region: '', city: '', location: '' };
                            handleLocationChange(next, val || geoFilters.country || '');
                          }}
                          style={{ width: '100%', background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 8, padding: '6px 10px', color: COLORS.text.primary, fontSize: 12 }}
                        >
                          <option value="">All States</option>
                          {geoMeta.levels.states.map((s) => (<option key={s} value={s}>{s}</option>))}
                        </select>
                      </div>
                    )}
                    {geoMeta.levels?.districts?.length > 0 && (
                      <div>
                        <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: COLORS.text.secondary, marginBottom: 4 }}>DISTRICT</label>
                        <select
                          value={geoFilters.district || ''}
                          onChange={(e) => {
                            const val = e.target.value;
                            const next = { ...geoFilters, district: val, city: '', location: '' };
                            handleLocationChange(next, val || geoFilters.state || '');
                          }}
                          style={{ width: '100%', background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 8, padding: '6px 10px', color: COLORS.text.primary, fontSize: 12 }}
                        >
                          <option value="">All Districts</option>
                          {geoMeta.levels.districts.map((d) => (<option key={d} value={d}>{d}</option>))}
                        </select>
                      </div>
                    )}
                    {geoMeta.levels?.regions?.length > 0 && (
                      <div>
                        <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: COLORS.text.secondary, marginBottom: 4 }}>REGION</label>
                        <select
                          value={geoFilters.region || ''}
                          onChange={(e) => {
                            const val = e.target.value;
                            const next = { ...geoFilters, region: val, city: '', location: '' };
                            handleLocationChange(next, val || geoFilters.state || '');
                          }}
                          style={{ width: '100%', background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 8, padding: '6px 10px', color: COLORS.text.primary, fontSize: 12 }}
                        >
                          <option value="">All Regions</option>
                          {geoMeta.levels.regions.map((r) => (<option key={r} value={r}>{r}</option>))}
                        </select>
                      </div>
                    )}
                    {geoMeta.levels?.cities?.length > 0 && (
                      <div>
                        <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: COLORS.text.secondary, marginBottom: 4 }}>CITY / AREA</label>
                        <select
                          value={geoFilters.city || ''}
                          onChange={(e) => {
                            const val = e.target.value;
                            const next = { ...geoFilters, city: val, location: '' };
                            handleLocationChange(next, val || geoFilters.district || geoFilters.state || '');
                          }}
                          style={{ width: '100%', background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 8, padding: '6px 10px', color: COLORS.text.primary, fontSize: 12 }}
                        >
                          <option value="">All Cities</option>
                          {geoMeta.levels.cities.map((ci) => (<option key={ci} value={ci}>{ci}</option>))}
                        </select>
                      </div>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <div style={{ fontSize: 12, color: COLORS.text.secondary, background: COLORS.bg.card, padding: 12, borderRadius: 8, border: `1px solid ${COLORS.bg.border}`, marginTop: 8 }}>
                <strong>Dataset contains no geographic columns.</strong> The forecasting pipeline, model selection, SHAP attribution, and charts are computed across the full dataset without geographic subdivision.
              </div>
            )}
          </div>
        )}



        {/* Dataset Upload (optional — demo datasets remain default) */}
        {canManageDatasets && <div style={{ marginTop: 4, background: COLORS.bg.dark, border: `1px solid ${COLORS.bg.border}`, borderRadius: 12, padding: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap', marginBottom: 12 }}>
            <div>
              <div style={{ fontSize: 14, fontWeight: 700, color: COLORS.text.primary }}>Dataset Upload</div>
              <div style={{ fontSize: 12, color: COLORS.text.secondary, marginTop: 2 }}>
                Optional CSV/Excel upload using the existing preprocessing + feature-engineering pipeline. Demo datasets stay available.
              </div>
            </div>
            <button
              onClick={handleUseDemoDataset}
              style={{
                background: 'transparent',
                border: `1px solid ${COLORS.bg.border}`,
                color: COLORS.text.secondary,
                borderRadius: 8,
                padding: '8px 12px',
                fontSize: 12,
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              Use Demo Dataset
            </button>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
            <div>
              <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: COLORS.text.secondary, marginBottom: 6 }}>FILE</label>
              <input
                type="file"
                accept=".csv,.xlsx"
                onChange={(e) => {
                  setUploadFile(e.target.files?.[0] || null);
                  setUploadError(null);
                }}
                style={{ width: '100%', color: COLORS.text.secondary, fontSize: 12 }}
              />
            </div>
            <div>
              <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: COLORS.text.secondary, marginBottom: 6 }}>DOMAIN</label>
              <select
                value={uploadDomain}
                onChange={(e) => setUploadDomain(e.target.value)}
                style={{
                  width: '100%',
                  background: COLORS.bg.card,
                  border: `1px solid ${COLORS.bg.border}`,
                  borderRadius: 8,
                  padding: '8px 10px',
                  color: COLORS.text.primary,
                  fontSize: 13,
                }}
              >
                <option value="retail">Retail</option>
                <option value="electricity">Electricity</option>
              </select>
            </div>
            <div style={{ display: 'flex', alignItems: 'flex-end' }}>
              <button
                onClick={handleUploadAndPrepare}
                disabled={uploadLoading}
                style={{
                  width: '100%',
                  background: uploadLoading ? THEME.bg.border : THEME.accent.primary,
                  borderRadius: THEME.radius.md,
                  color: '#fff',
                  border: 'none',
                  padding: '10px 14px',
                  fontWeight: 600,
                  cursor: uploadLoading ? 'not-allowed' : 'pointer',
                }}
              >
                {uploadLoading ? 'Uploading & Preparing...' : 'Upload → Validate → Prepare'}
              </button>
            </div>
          </div>
          {uploadFile && (
            <div style={{ marginTop: 10, fontSize: 12, color: COLORS.text.secondary }}>
              Selected: <strong style={{ color: COLORS.text.primary }}>{uploadFile.name}</strong>
              {' · '}{(uploadFile.size / 1024).toFixed(1)} KB
            </div>
          )}
          {uploadError && (
            <div style={{ marginTop: 12, padding: '12px 14px', borderRadius: 10, background: '#ef44441a', border: '1px solid #ef444455', color: '#fca5a5', fontSize: 13, lineHeight: 1.5 }}>
              <strong>Upload / Validation Issue:</strong> {uploadError}
            </div>
          )}

          {uploadTargetConfirmation && (
            <div style={{ marginTop: 14, padding: 16, borderRadius: 12, background: '#f59e0b14', border: '1px solid #f59e0b55' }}>
              <div style={{ fontSize: 14, fontWeight: 700, color: '#fbbf24', marginBottom: 6 }}>
                Confirm Schema Mapping ({uploadTargetConfirmation.filename})
              </div>
              <p style={{ fontSize: 12, color: COLORS.text.secondary, margin: '0 0 12px', lineHeight: 1.5 }}>
                {uploadTargetConfirmation.actionableHint}
              </p>

              {Array.isArray(uploadTargetConfirmation.timeOptions) && uploadTargetConfirmation.timeOptions.length > 0 && (
                <div style={{ marginBottom: 12 }}>
                  <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: COLORS.text.secondary, textTransform: 'uppercase', marginBottom: 6 }}>
                    Timestamp / Date Column
                  </label>
                  <select
                    value={selectedUploadTimeCol || uploadTargetConfirmation.timeColumn || ''}
                    onChange={(e) => setSelectedUploadTimeCol(e.target.value)}
                    style={{
                      width: '100%',
                      maxWidth: 380,
                      background: COLORS.bg.dark,
                      border: `1px solid ${uploadTargetConfirmation.needsTimeConfirmation ? COLORS.warning : COLORS.bg.border}`,
                      borderRadius: 8,
                      padding: '8px 10px',
                      color: COLORS.text.primary,
                      fontSize: 13,
                      fontWeight: 600,
                      outline: 'none',
                    }}
                  >
                    {uploadTargetConfirmation.timeOptions.map((opt) => (
                      <option key={opt.name} value={opt.name}>
                        {opt.name}{typeof opt.confidence === 'number' ? ` (${Math.round(opt.confidence * 100)}%)` : ''}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              <div style={{ fontSize: 11, fontWeight: 700, color: COLORS.text.secondary, textTransform: 'uppercase', marginBottom: 6 }}>
                Forecast Target Variable
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginBottom: 12 }}>
                {(uploadTargetConfirmation.candidates || []).map((cand) => {
                  const isChosen = selectedUploadTarget === cand.name;
                  return (
                    <label
                      key={cand.name}
                      style={{
                        display: 'flex',
                        alignItems: 'flex-start',
                        gap: 10,
                        padding: '10px 12px',
                        borderRadius: 8,
                        cursor: 'pointer',
                        background: isChosen ? `${COLORS.primary}20` : COLORS.bg.dark,
                        border: `1px solid ${isChosen ? COLORS.primary : COLORS.bg.border}`,
                      }}
                    >
                      <input
                        type="radio"
                        name="upload-target-candidate"
                        checked={isChosen}
                        onChange={() => setSelectedUploadTarget(cand.name)}
                        style={{ marginTop: 3 }}
                      />
                      <div style={{ flex: 1 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                          <span style={{ fontSize: 13, fontWeight: 700, color: COLORS.text.primary }}>{cand.name}</span>
                          {typeof cand.confidence === 'number' && (
                            <span style={{ fontSize: 11, padding: '2px 7px', borderRadius: 6, background: `${COLORS.primary}22`, color: COLORS.primary, fontWeight: 600 }}>
                              {Math.round(cand.confidence * 100)}% confidence
                            </span>
                          )}
                        </div>
                        {cand.reason && (
                          <div style={{ fontSize: 11, color: COLORS.text.secondary, marginTop: 2 }}>{cand.reason}</div>
                        )}
                        {Array.isArray(cand.sample_values) && cand.sample_values.length > 0 && (
                          <div style={{ fontSize: 11, color: COLORS.text.muted, marginTop: 2 }}>
                            Samples: {cand.sample_values.slice(0, 4).join(', ')}
                          </div>
                        )}
                      </div>
                    </label>
                  );
                })}
              </div>

              {Array.isArray(uploadTargetConfirmation.warnings) && uploadTargetConfirmation.warnings.length > 0 && (
                <div style={{ marginBottom: 10, fontSize: 11, color: '#fcd34d', lineHeight: 1.5 }}>
                  <strong>Validation Notes:</strong> {uploadTargetConfirmation.warnings.join(' | ')}
                </div>
              )}

              <button
                type="button"
                onClick={() => handleConfirmUploadTarget(selectedUploadTarget, selectedUploadTimeCol)}
                disabled={uploadLoading || !selectedUploadTarget}
                style={{
                  background: uploadLoading || !selectedUploadTarget ? THEME.bg.border : THEME.accent.primary,
                  color: '#fff',
                  border: 'none',
                  borderRadius: 8,
                  padding: '9px 16px',
                  fontSize: 13,
                  fontWeight: 700,
                  cursor: uploadLoading || !selectedUploadTarget ? 'not-allowed' : 'pointer',
                }}
              >
                {uploadLoading ? 'Preparing Selected Mapping...' : `Confirm Mapping (${selectedUploadTarget || 'Select'}) & Prepare`}
              </button>
            </div>
          )}

          {uploadInfo && (
            <div style={{ marginTop: 14, padding: 14, borderRadius: 12, background: COLORS.bg.dark, border: `1px solid ${COLORS.bg.border}`, fontSize: 12, color: COLORS.text.secondary, lineHeight: 1.65 }}>
              {(() => {
                const prepSum = uploadProcess?.preprocessing_summary;
                const fmtRaw = prepSum?.dataset_format || uploadValidation?.dataset_format || 'tabular_single';
                const hasGeo = Boolean(prepSum?.geographic_info?.has_geography || uploadValidation?.is_multiseries || (uploadValidation?.geographic_columns || []).length > 0);
                const structureLabel = fmtRaw === 'wide_multiseries'
                  ? 'Wide-Format Geographic Multi-Series'
                  : ((prepSum?.selected_predictors || uploadValidation?.predictors || []).length > 0
                    ? 'Multi-Feature Time Series'
                    : 'Single-Series Time Series');
                const detTime = prepSum?.detected_timestamp || uploadProcess?.time_column || uploadValidation?.time_column || '—';
                const detTarget = prepSum?.detected_target || uploadProcess?.target || uploadValidation?.target || '—';
                const detUnit = prepSum?.unit || uploadProcess?.unit || uploadValidation?.unit;
                const detFreqRaw = prepSum?.detected_frequency || uploadProcess?.detected_frequency || uploadValidation?.temporal_frequency || 'unknown';
                const freqMeta = formatFrequencyAndChronology(detFreqRaw, uploadValidation?.is_chronological, uploadValidation?.data_quality_summary);
                const predsList = prepSum?.selected_predictors || uploadValidation?.predictors || [];
                const geoSeries = prepSum?.geographic_info?.detected_geographic_series || uploadValidation?.detected_geographic_series || [];
                const parentTotals = prepSum?.geographic_info?.parent_totals || [];
                const roleItems = summarizeSemanticMappings(uploadValidation?.semantic_mappings);
                const warnings = uploadValidation?.validation_warnings || [];
                const hints = uploadValidation?.actionable_hints || [];
                const numericCols = uploadValidation?.numeric_columns || [];
                const catCols = uploadValidation?.categorical_columns || [];
                const weatherCalendarCols = roleItems.filter((r) => r.role === 'weather' || r.role === 'calendar').map((r) => r.column);
                const excludedCols = roleItems.filter((r) => r.role === 'identifier' || r.role === 'ignore_pii').map((r) => `${r.column} (${r.role === 'ignore_pii' ? 'PII' : 'ID'})`);

                return (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                      <div>
                        <strong style={{ color: COLORS.text.primary, fontSize: 13 }}>{uploadInfo.filename}</strong>
                        {' · '}{uploadInfo.row_count} rows × {uploadInfo.column_count} cols
                      </div>
                      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                        {uploadValidation && (
                          <span style={{ padding: '2px 8px', borderRadius: 6, fontSize: 11, fontWeight: 700, background: uploadValidation.is_valid ? '#10b98122' : '#ef444422', color: uploadValidation.is_valid ? '#34d399' : '#f87171' }}>
                            Validation: {uploadValidation.is_valid ? 'Passed' : 'Failed'}
                          </span>
                        )}
                        {uploadProcess && (
                          <span style={{ padding: '2px 8px', borderRadius: 6, fontSize: 11, fontWeight: 700, background: uploadProcess.features_ready ? '#3b82f622' : '#f59e0b22', color: uploadProcess.features_ready ? '#60a5fa' : '#fbbf24' }}>
                            {uploadProcess.features_ready ? 'Ready for Forecasting' : 'Not Prepared'}
                          </span>
                        )}
                        {uploadValidation?.is_valid && !uploadTargetConfirmation && Array.isArray(uploadInfo.columns) && uploadInfo.columns.length > 1 && (
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedUploadTarget(detTarget !== '—' ? detTarget : (uploadValidation?.target || ''));
                              setSelectedUploadTimeCol(detTime !== '—' ? detTime : (uploadValidation?.time_column || ''));
                              setShowManualMappingEditor((prev) => !prev);
                            }}
                            style={{
                              background: 'transparent',
                              color: COLORS.primary,
                              border: `1px solid ${COLORS.primary}55`,
                              borderRadius: 6,
                              padding: '2px 8px',
                              fontSize: 11,
                              fontWeight: 600,
                              cursor: 'pointer',
                            }}
                          >
                            {showManualMappingEditor ? 'Hide Mapping Editor' : 'Change Timestamp / Target'}
                          </button>
                        )}
                      </div>
                    </div>

                    {showManualMappingEditor && uploadValidation?.is_valid && !uploadTargetConfirmation && (
                      <div style={{ padding: 10, borderRadius: 8, background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'flex-end' }}>
                        <div style={{ minWidth: 180, flex: 1 }}>
                          <label style={{ display: 'block', fontSize: 10, color: COLORS.text.muted, textTransform: 'uppercase', marginBottom: 4 }}>Timestamp Column</label>
                          <select
                            value={selectedUploadTimeCol}
                            onChange={(e) => setSelectedUploadTimeCol(e.target.value)}
                            style={{ width: '100%', background: COLORS.bg.dark, border: `1px solid ${COLORS.bg.border}`, borderRadius: 6, padding: '6px 8px', color: COLORS.text.primary, fontSize: 12 }}
                          >
                            {(uploadInfo.columns || []).map((c) => <option key={c} value={c}>{c}</option>)}
                          </select>
                        </div>
                        <div style={{ minWidth: 180, flex: 1 }}>
                          <label style={{ display: 'block', fontSize: 10, color: COLORS.text.muted, textTransform: 'uppercase', marginBottom: 4 }}>Target Column</label>
                          <select
                            value={selectedUploadTarget}
                            onChange={(e) => setSelectedUploadTarget(e.target.value)}
                            style={{ width: '100%', background: COLORS.bg.dark, border: `1px solid ${COLORS.bg.border}`, borderRadius: 6, padding: '6px 8px', color: COLORS.text.primary, fontSize: 12 }}
                          >
                            {(uploadInfo.columns || []).filter((c) => c !== selectedUploadTimeCol).map((c) => <option key={c} value={c}>{c}</option>)}
                          </select>
                        </div>
                        <button
                          type="button"
                          disabled={uploadLoading || !selectedUploadTarget || !selectedUploadTimeCol}
                          onClick={async () => {
                            setUploadLoading(true);
                            setUploadError(null);
                            try {
                              const reval = await validateDataset({
                                datasetId: uploadInfo.dataset_id,
                                domain: uploadDomain,
                                accessToken,
                                target: selectedUploadTarget,
                                timeColumn: selectedUploadTimeCol,
                              });
                              setUploadValidation(reval);
                              const proc = await preprocessDataset({
                                datasetId: uploadInfo.dataset_id,
                                accessToken,
                                target: selectedUploadTarget,
                                timeColumn: selectedUploadTimeCol,
                              });
                              await finalizePreparedUpload(proc, uploadInfo.dataset_id, uploadDomain, {
                                target: selectedUploadTarget,
                                timeColumn: selectedUploadTimeCol,
                              });
                            } catch (err) {
                              setUploadError(err.message || 'Unable to apply selected column mapping.');
                            } finally {
                              setUploadLoading(false);
                            }
                          }}
                          style={{ background: COLORS.primary, color: '#fff', border: 'none', borderRadius: 6, padding: '7px 14px', fontSize: 12, fontWeight: 700, cursor: uploadLoading ? 'not-allowed' : 'pointer' }}
                        >
                          {uploadLoading ? 'Applying...' : 'Apply & Re-prepare'}
                        </button>
                      </div>
                    )}

                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 8 }}>
                      <div><strong style={{ color: COLORS.text.primary }}>Structure:</strong> {structureLabel}</div>
                      <div><strong style={{ color: COLORS.text.primary }}>Timestamp:</strong> {detTime}</div>
                      <div><strong style={{ color: COLORS.text.primary }}>Target:</strong> {detTarget}{detUnit && detUnit !== 'Unspecified in source' ? ` (${detUnit})` : ''}</div>
                      <div>
                        <strong style={{ color: COLORS.text.primary }}>Frequency:</strong> {freqMeta.label} · {freqMeta.chronologicalText}
                        {freqMeta.regularityNote ? ` (${freqMeta.regularityNote})` : ''}
                      </div>
                    </div>

                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 6 }}>
                      <div>
                        <strong style={{ color: COLORS.text.primary }}>Predictors ({predsList.length}):</strong>{' '}
                        {predsList.length > 0 ? predsList.slice(0, 10).join(', ') + (predsList.length > 10 ? ` (+${predsList.length - 10} more)` : '') : 'Univariate target & calendar/lag features'}
                      </div>
                      {weatherCalendarCols.length > 0 && (
                        <div><strong style={{ color: COLORS.text.primary }}>Weather / Calendar:</strong> {weatherCalendarCols.join(', ')}</div>
                      )}
                      {(numericCols.length > 0 || catCols.length > 0) && (
                        <div>
                          <strong style={{ color: COLORS.text.primary }}>Feature Types:</strong> {numericCols.length} numeric · {catCols.length} categorical
                        </div>
                      )}
                      {excludedCols.length > 0 && (
                        <div><strong style={{ color: COLORS.warning }}>Identifiers / PII Excluded:</strong> {excludedCols.join(', ')}</div>
                      )}
                    </div>

                    <div>
                      <strong style={{ color: COLORS.text.primary }}>Geographic Scope:</strong>{' '}
                      {hasGeo
                        ? (geoSeries.length > 0
                          ? `Detected ${geoSeries.length} ${prepSum?.geographic_info?.geographic_level || uploadValidation?.geographic_level || 'geographic'} series (${geoSeries.slice(0, 6).join(', ')}${geoSeries.length > 6 ? '…' : ''})${parentTotals.length ? ` · Parent total(s) excluded from sum: ${parentTotals.join(', ')}` : ''}`
                          : `Geographic attributes detected (${(uploadValidation?.geographic_columns || []).join(', ')})`)
                        : 'No geographic columns detected — full dataset will be forecasted cleanly without geographic filters.'}
                    </div>

                    {roleItems.length > 0 && (
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, paddingTop: 4 }}>
                        {roleItems.slice(0, 12).map((item) => {
                          const toneColor =
                            item.tone === 'success' ? COLORS.success
                              : item.tone === 'danger' ? COLORS.accent
                              : item.tone === 'warning' ? COLORS.warning
                              : item.tone === 'teal' ? '#2dd4bf'
                              : COLORS.primary;
                          return (
                            <span
                              key={item.column}
                              title={item.reason || `${item.roleLabel}${item.confidencePct !== null ? ` (${item.confidencePct}%)` : ''}`}
                              style={{
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: 4,
                                padding: '2px 7px',
                                borderRadius: 6,
                                fontSize: 11,
                                background: `${toneColor}16`,
                                border: `1px solid ${toneColor}44`,
                                color: COLORS.text.primary,
                              }}
                            >
                              <strong style={{ color: toneColor }}>{item.roleLabel}:</strong> {item.column}
                              {item.confidencePct !== null && (
                                <span style={{ color: COLORS.text.muted, fontSize: 10 }}>({item.confidencePct}%)</span>
                              )}
                            </span>
                          );
                        })}
                        {roleItems.length > 12 && (
                          <span style={{ fontSize: 11, color: COLORS.text.muted, alignSelf: 'center' }}>
                            +{roleItems.length - 12} more columns
                          </span>
                        )}
                      </div>
                    )}

                    {(warnings.length > 0 || hints.length > 0) && (
                      <div style={{ padding: '8px 10px', borderRadius: 8, background: '#f59e0b12', border: '1px solid #f59e0b40', fontSize: 11, lineHeight: 1.5 }}>
                        {warnings.length > 0 && (
                          <div style={{ color: '#fcd34d' }}><strong>Validation Warnings:</strong> {warnings.join(' | ')}</div>
                        )}
                        {hints.length > 0 && (
                          <div style={{ color: THEME.accent.primaryLight, marginTop: warnings.length > 0 ? 3 : 0 }}>
                            <strong>Actionable Hints:</strong> {hints.join(' | ')}
                          </div>
                        )}
                      </div>
                    )}

                    {prepSum && (
                      <div style={{ paddingTop: 6, borderTop: `1px solid ${COLORS.bg.border}66` }}>
                        <strong style={{ color: COLORS.text.primary }}>Preprocessing Summary:</strong>{' '}
                        {prepSum.original_rows} original → {prepSum.final_observations} final observations
                        {' · '}Missing handled: {prepSum.missing_values_handled}
                        {' · '}Duplicates consolidated: {prepSum.duplicate_records_handled}
                        {' · '}Rows removed: {prepSum.rows_removed}
                        {prepSum.rows_removed > 0 && prepSum.rows_removed_reason ? ` (${prepSum.rows_removed_reason})` : ''}
                        {' · '}Splits (Train/Val/Test): {prepSum.train_rows} / {prepSum.validation_rows} / {prepSum.test_rows}
                      </div>
                    )}

                    {uploadProcess?.features_ready && uploadValidation?.is_valid !== false && !uploadTargetConfirmation && (
                      <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: 4 }}>
                        <button
                          type="button"
                          onClick={() => handleTabSwitch('forecast')}
                          style={{
                            background: COLORS.primary,
                            color: '#fff',
                            border: 'none',
                            borderRadius: 8,
                            padding: '8px 16px',
                            fontSize: 12,
                            fontWeight: 700,
                            cursor: 'pointer',
                          }}
                        >
                          Proceed to Forecasting →
                        </button>
                      </div>
                    )}
                  </div>
                );
              })()}
            </div>
          )}
        </div>}
        </div>
      )}

      {/* ─── 3. FORECAST HISTORY (INTEGRATED AUDIT & RETRIEVAL) ─── */}
      {primaryTab === 'history' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20, fontFamily: THEME.font.sans }}>
          {/* Forecast History & Audit Log Card */}
          <div style={{ background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 16, padding: 24 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16, flexWrap: 'wrap', gap: 12 }}>
              <div>
                <h2 style={{ fontSize: 20, fontWeight: 800, color: COLORS.text.primary, margin: 0 }}>
                  Forecast History &amp; Audit Log
                </h2>
                <p style={{ fontSize: 13, color: COLORS.text.secondary, margin: '4px 0 0' }}>
                  Audit past forecast executions, compare historical runs, export results, and reload models into the workspace.
                </p>
              </div>
              <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
                <button
                  type="button"
                  onClick={handleExportHistoryCsv}
                  disabled={historyRuns.length === 0}
                  style={{
                    background: COLORS.bg.dark,
                    border: `1px solid ${COLORS.bg.border}`,
                    color: COLORS.text.primary,
                    borderRadius: 8,
                    padding: '8px 12px',
                    fontSize: 12,
                    fontWeight: 600,
                    cursor: historyRuns.length === 0 ? 'not-allowed' : 'pointer',
                  }}
                >
                  Export CSV
                </button>
                <button
                  type="button"
                  onClick={handleExportHistoryJson}
                  disabled={historyRuns.length === 0}
                  style={{
                    background: COLORS.bg.dark,
                    border: `1px solid ${COLORS.bg.border}`,
                    color: COLORS.text.primary,
                    borderRadius: 8,
                    padding: '8px 12px',
                    fontSize: 12,
                    fontWeight: 600,
                    cursor: historyRuns.length === 0 ? 'not-allowed' : 'pointer',
                  }}
                >
                  Export JSON
                </button>
                <button
                  type="button"
                  onClick={loadForecastHistory}
                  disabled={historyLoading}
                  style={{
                    background: THEME.accent.primary,
                    color: '#fff',
                    border: 'none',
                    borderRadius: 8,
                    padding: '8px 14px',
                    fontSize: 12,
                    fontWeight: 700,
                    cursor: historyLoading ? 'not-allowed' : 'pointer',
                  }}
                >
                  {historyLoading ? 'Refreshing...' : 'Refresh History'}
                </button>
              </div>
            </div>

            {/* Search & Filter Bar */}
            <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center', marginBottom: 16, background: COLORS.bg.dark, padding: 12, borderRadius: 10, border: `1px solid ${COLORS.bg.border}` }}>
              <div style={{ flex: 1, minWidth: 200 }}>
                <input
                  type="text"
                  placeholder="Search runs by model, domain, or ID..."
                  value={historySearch}
                  onChange={(e) => setHistorySearch(e.target.value)}
                  style={{
                    width: '100%',
                    background: COLORS.bg.card,
                    border: `1px solid ${COLORS.bg.border}`,
                    borderRadius: 8,
                    padding: '8px 12px',
                    color: COLORS.text.primary,
                    fontSize: 13,
                    outline: 'none',
                  }}
                />
              </div>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                <span style={{ fontSize: 11, color: COLORS.text.muted, fontWeight: 700, textTransform: 'uppercase' }}>Domain:</span>
                <select
                  value={historyDomainFilter}
                  onChange={(e) => setHistoryDomainFilter(e.target.value)}
                  style={{
                    background: COLORS.bg.card,
                    border: `1px solid ${COLORS.bg.border}`,
                    borderRadius: 8,
                    padding: '6px 10px',
                    color: COLORS.text.primary,
                    fontSize: 12,
                  }}
                >
                  <option value="all">All Domains</option>
                  <option value="retail">Retail</option>
                  <option value="electricity">Electricity</option>
                </select>
              </div>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                <span style={{ fontSize: 11, color: COLORS.text.muted, fontWeight: 700, textTransform: 'uppercase' }}>Type:</span>
                <select
                  value={historyTypeFilter}
                  onChange={(e) => setHistoryTypeFilter(e.target.value)}
                  style={{
                    background: COLORS.bg.card,
                    border: `1px solid ${COLORS.bg.border}`,
                    borderRadius: 8,
                    padding: '6px 10px',
                    color: COLORS.text.primary,
                    fontSize: 12,
                  }}
                >
                  <option value="all">All Types</option>
                  <option value="test">Test Evaluation</option>
                  <option value="future">Future Forecast</option>
                </select>
              </div>
            </div>

            {historyNotification && (
              <div style={{ marginBottom: 14, padding: '10px 14px', borderRadius: 8, background: `${COLORS.success}18`, border: `1px solid ${COLORS.success}44`, color: COLORS.success, fontSize: 13, fontWeight: 600 }}>
                {historyNotification}
              </div>
            )}

            {historyError && (
              <div style={{ background: `${COLORS.accent}18`, border: `1px solid ${COLORS.accent}44`, borderRadius: 10, padding: '12px 14px', color: COLORS.accent, fontSize: 13, marginBottom: 12 }}>
                {historyError}
              </div>
            )}

            {!historyError && !historyLoading && filteredHistoryRuns.length === 0 && (
              <div style={{ padding: '24px 0', textAlign: 'center', color: COLORS.text.muted, fontSize: 13 }}>
                No historical forecast runs match the criteria.
              </div>
            )}

            {filteredHistoryRuns.length > 0 && (
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
                  <thead>
                    <tr style={{ color: COLORS.text.secondary, textAlign: 'left', borderBottom: `1px solid ${COLORS.bg.border}` }}>
                      <th style={{ padding: '10px 12px', fontWeight: 700 }}>Time</th>
                      <th style={{ padding: '10px 12px', fontWeight: 700 }}>Domain</th>
                      <th style={{ padding: '10px 12px', fontWeight: 700 }}>Model</th>
                      <th style={{ padding: '10px 12px', fontWeight: 700 }}>Type</th>
                      <th style={{ padding: '10px 12px', fontWeight: 700 }}>Horizon &amp; Points</th>
                      <th style={{ padding: '10px 12px', fontWeight: 700 }}>Key Metrics</th>
                      <th style={{ padding: '10px 12px', fontWeight: 700, textAlign: 'right' }}>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredHistoryRuns.map((run) => {
                      const ts = run.timestamp ? new Date(run.timestamp) : null;
                      const timeLabel = ts && !Number.isNaN(ts.getTime())
                        ? ts.toLocaleString(undefined, {
                            month: 'short',
                            day: 'numeric',
                            hour: '2-digit',
                            minute: '2-digit',
                          })
                        : '—';
                      const typeLabel = run.forecast_type === 'future' ? 'Future Forecast' : 'Test Evaluation';
                      const modelLabel = String(run.model || '').replace(/_/g, ' ');
                      let metricsLabel = `${run.prediction_count || 0} pts`;
                      if (run.metrics) {
                        const rmse = run.metrics.rmse != null ? `RMSE ${formatNumber(run.metrics.rmse)}` : null;
                        const mape = run.metrics.mape != null ? `MAPE ${formatMape(run.metrics.mape)}` : null;
                        metricsLabel = [rmse, mape].filter(Boolean).join(' · ') || metricsLabel;
                      }
                      return (
                        <tr key={run.run_id} style={{ color: COLORS.text.primary, borderBottom: `1px solid ${COLORS.bg.border}33` }}>
                          <td style={{ padding: '12px', whiteSpace: 'nowrap' }}>{timeLabel}</td>
                          <td style={{ padding: '12px' }}>
                            <span
                              style={{
                                background: run.domain === 'electricity' ? `${COLORS.secondary}18` : `${COLORS.primary}18`,
                                color: run.domain === 'electricity' ? COLORS.secondary : COLORS.primary,
                                border: `1px solid ${run.domain === 'electricity' ? COLORS.secondary : COLORS.primary}33`,
                                borderRadius: 6,
                                padding: '2px 8px',
                                fontSize: 11,
                                fontWeight: 700,
                                textTransform: 'uppercase',
                              }}
                            >
                              {run.domain}
                            </span>
                          </td>
                          <td style={{ padding: '12px', fontWeight: 700, textTransform: 'capitalize' }}>{modelLabel}</td>
                          <td style={{ padding: '12px' }}>{typeLabel}</td>
                          <td style={{ padding: '12px', color: COLORS.text.secondary }}>
                            {run.horizon ? `h=${run.horizon} (${run.prediction_count || 0} pts)` : `${run.prediction_count || 0} pts`}
                          </td>
                          <td style={{ padding: '12px', color: COLORS.text.primary, fontFamily: "'Space Mono', monospace" }}>{metricsLabel}</td>
                          <td style={{ padding: '12px', textAlign: 'right' }}>
                            <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end', alignItems: 'center' }}>
                              <button
                                type="button"
                                onClick={() => handleLoadHistoricalRun(run)}
                                style={{
                                  background: THEME.accent.primary,
                                  color: '#fff',
                                  border: 'none',
                                  borderRadius: 8,
                                  padding: '6px 12px',
                                  fontSize: 12,
                                  fontWeight: 700,
                                  cursor: 'pointer',
                                }}
                              >
                                Load into Workspace
                              </button>
                              <button
                                type="button"
                                onClick={() => handleExportSingleRunJson(run)}
                                style={{
                                  background: COLORS.bg.dark,
                                  border: `1px solid ${COLORS.bg.border}`,
                                  color: COLORS.text.secondary,
                                  borderRadius: 8,
                                  padding: '6px 10px',
                                  fontSize: 12,
                                  fontWeight: 600,
                                  cursor: 'pointer',
                                }}
                              >
                                JSON
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Side-by-Side Run Comparison Tool */}
          {historyRuns.length >= 2 && (
            <div style={{ background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 16, padding: 24 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16, flexWrap: 'wrap', gap: 12 }}>
                <div>
                  <h3 style={{ fontSize: 16, fontWeight: 700, color: COLORS.text.primary, margin: 0 }}>
                    Side-by-Side Run Comparison
                  </h3>
                  <p style={{ fontSize: 12, color: COLORS.text.secondary, margin: '2px 0 0' }}>
                    Select any two historical runs to compare accuracy metrics and evaluate improvement.
                  </p>
                </div>
                <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
                  <select
                    value={compareRunAId}
                    onChange={(e) => setCompareRunAId(e.target.value)}
                    style={{
                      background: COLORS.bg.dark,
                      border: `1px solid ${COLORS.primary}`,
                      borderRadius: 8,
                      padding: '6px 10px',
                      color: COLORS.primary,
                      fontSize: 12,
                      fontWeight: 700,
                    }}
                  >
                    <option value="">Select Run A</option>
                    {historyRuns.map((r) => (
                      <option key={r.run_id} value={r.run_id}>
                        Run A: {r.domain} · {r.model} ({new Date(r.timestamp || Date.now()).toLocaleTimeString()})
                      </option>
                    ))}
                  </select>
                  <select
                    value={compareRunBId}
                    onChange={(e) => setCompareRunBId(e.target.value)}
                    style={{
                      background: COLORS.bg.dark,
                      border: `1px solid ${COLORS.secondary}`,
                      borderRadius: 8,
                      padding: '6px 10px',
                      color: COLORS.secondary,
                      fontSize: 12,
                      fontWeight: 700,
                    }}
                  >
                    <option value="">Select Run B</option>
                    {historyRuns.map((r) => (
                      <option key={r.run_id} value={r.run_id}>
                        Run B: {r.domain} · {r.model} ({new Date(r.timestamp || Date.now()).toLocaleTimeString()})
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              {runA && runB ? (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 16 }}>
                  {/* Run A Card */}
                  <div style={{ background: COLORS.bg.dark, padding: 16, borderRadius: 12, border: `1px solid ${COLORS.primary}44` }}>
                    <div style={{ fontSize: 11, fontWeight: 800, color: COLORS.primary, textTransform: 'uppercase' }}>Run A</div>
                    <div style={{ fontSize: 16, fontWeight: 800, color: COLORS.text.primary, marginTop: 4 }}>
                      {String(runA.model || '').replace(/_/g, ' ')}
                    </div>
                    <div style={{ fontSize: 12, color: COLORS.text.secondary, marginTop: 2 }}>{runA.domain} · {runA.forecast_type}</div>
                    <div style={{ marginTop: 12, display: 'flex', flexDirection: 'column', gap: 6, fontSize: 13 }}>
                      <div>RMSE: <strong style={{ color: COLORS.text.primary }}>{runA.metrics?.rmse != null ? formatNumber(runA.metrics.rmse) : 'N/A'}</strong></div>
                      <div>MAPE: <strong style={{ color: COLORS.text.primary }}>{runA.metrics?.mape != null ? formatMape(runA.metrics.mape) : 'N/A'}</strong></div>
                      <div>MAE: <strong style={{ color: COLORS.text.primary }}>{runA.metrics?.mae != null ? formatNumber(runA.metrics.mae) : 'N/A'}</strong></div>
                    </div>
                  </div>

                  {/* Comparison Delta */}
                  <div style={{ background: COLORS.bg.dark, padding: 16, borderRadius: 12, border: `1px solid ${COLORS.bg.border}`, display: 'flex', flexDirection: 'column', justifyContent: 'center', textAlign: 'center' }}>
                    <div style={{ fontSize: 11, fontWeight: 800, color: COLORS.text.muted, textTransform: 'uppercase' }}>Performance Delta</div>
                    {rmseDelta != null ? (
                      <div style={{ marginTop: 8 }}>
                        <div style={{ fontSize: 22, fontWeight: 900, color: rmseDelta < 0 ? COLORS.success : COLORS.accent }}>
                          {rmseDelta < 0 ? '− ' : '+ '}{Math.abs(rmseDelta).toFixed(1)}%
                        </div>
                        <div style={{ fontSize: 12, color: COLORS.text.secondary, marginTop: 4 }}>
                          {rmseDelta < 0 ? 'Run B has lower RMSE (better accuracy)' : 'Run A has lower RMSE (better accuracy)'}
                        </div>
                      </div>
                    ) : (
                      <div style={{ fontSize: 12, color: COLORS.text.muted, marginTop: 8 }}>
                        Metrics not directly comparable
                      </div>
                    )}
                  </div>

                  {/* Run B Card */}
                  <div style={{ background: COLORS.bg.dark, padding: 16, borderRadius: 12, border: `1px solid ${COLORS.secondary}44` }}>
                    <div style={{ fontSize: 11, fontWeight: 800, color: COLORS.secondary, textTransform: 'uppercase' }}>Run B</div>
                    <div style={{ fontSize: 16, fontWeight: 800, color: COLORS.text.primary, marginTop: 4 }}>
                      {String(runB.model || '').replace(/_/g, ' ')}
                    </div>
                    <div style={{ fontSize: 12, color: COLORS.text.secondary, marginTop: 2 }}>{runB.domain} · {runB.forecast_type}</div>
                    <div style={{ marginTop: 12, display: 'flex', flexDirection: 'column', gap: 6, fontSize: 13 }}>
                      <div>RMSE: <strong style={{ color: COLORS.text.primary }}>{runB.metrics?.rmse != null ? formatNumber(runB.metrics.rmse) : 'N/A'}</strong></div>
                      <div>MAPE: <strong style={{ color: COLORS.text.primary }}>{runB.metrics?.mape != null ? formatMape(runB.metrics.mape) : 'N/A'}</strong></div>
                      <div>MAE: <strong style={{ color: COLORS.text.primary }}>{runB.metrics?.mae != null ? formatNumber(runB.metrics.mae) : 'N/A'}</strong></div>
                    </div>
                  </div>
                </div>
              ) : (
                <div style={{ padding: 16, background: COLORS.bg.dark, borderRadius: 10, textAlign: 'center', color: COLORS.text.muted, fontSize: 13 }}>
                  Select Run A and Run B above to compare side-by-side metrics and calculate accuracy delta.
                </div>
              )}
            </div>
          )}

          {/* Historical Summary Metrics Cards */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 16 }}>
            <div style={{ background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 12, padding: 16 }}>
              <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase', fontWeight: 700 }}>Total Executions</div>
              <div style={{ fontSize: 24, fontWeight: 900, color: COLORS.primary, marginTop: 4 }}>{historyRuns.length}</div>
            </div>
            <div style={{ background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 12, padding: 16 }}>
              <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase', fontWeight: 700 }}>Retail Runs</div>
              <div style={{ fontSize: 24, fontWeight: 900, color: COLORS.text.primary, marginTop: 4 }}>
                {historyRuns.filter((r) => r.domain === 'retail').length}
              </div>
            </div>
            <div style={{ background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 12, padding: 16 }}>
              <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase', fontWeight: 700 }}>Electricity Runs</div>
              <div style={{ fontSize: 24, fontWeight: 900, color: COLORS.secondary, marginTop: 4 }}>
                {historyRuns.filter((r) => r.domain === 'electricity').length}
              </div>
            </div>
            <div style={{ background: COLORS.bg.card, border: `1px solid ${COLORS.bg.border}`, borderRadius: 12, padding: 16 }}>
              <div style={{ fontSize: 11, color: COLORS.text.muted, textTransform: 'uppercase', fontWeight: 700 }}>Best Historical RMSE</div>
              <div style={{ fontSize: 24, fontWeight: 900, color: COLORS.success, marginTop: 4 }}>
                {bestHistoricalRmse != null ? formatNumber(bestHistoricalRmse) : '—'}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

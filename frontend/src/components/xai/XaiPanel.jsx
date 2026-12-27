// Shared reusable XAI visualization & AI Narrative panel for SmartXSense.
// Used by both Forecasting -> Explainability (XAI) and Sidebar -> Explainability.

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart, Bar, Cell, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine, ResponsiveContainer,
} from 'recharts';
import {
  Sparkles, AlertCircle, Layers, List, ArrowUpRight, ArrowDownRight, Minus, ChevronLeft, ChevronRight, Scale, RefreshCw, Info,
} from 'lucide-react';
import { explainForecast, generateXaiNarrative } from '../../services/mlApi';
import { THEME, STYLES } from '../../styles/theme';
import {
  FEATURE_GROUP_COLORS,
  aggregateByFeatureGroup,
  compareShapAndLime,
  formatXaiNumber,
  isLimeSupportedModel,
  normalizeAttributionRows,
} from '../../utils/xaiHelpers';

const MODE_OPTIONS = [
  { id: 'shap_global', label: 'SHAP Global' },
  { id: 'shap_local', label: 'SHAP Local Waterfall' },
  { id: 'lime_local', label: 'LIME (Local)' },
  { id: 'compare', label: 'SHAP vs LIME' },
];

// Display-only helper: strip date/timestamp mentions from AI Explanation text without altering backend data.
function stripTimestampsForDisplay(text) {
  if (!text) return '';
  return String(text)
    .replace(/\s+(?:at|on|for)\s+\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)?/gi, '')
    .replace(/\b\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)?\b/g, '')
    .replace(/\s+at\s+this\s+validation\s+timestamp/gi, ' for this observation')
    .replace(/\s+for\s+this\s+specific\s+timestamp/gi, ' for this observation')
    .replace(/\s{2,}/g, ' ')
    .replace(/\s+([.,;:])/g, '$1')
    .trim();
}

export default function XaiPanel({
  domain,
  model,
  datasetId,
  datasetName,
  datasetHash,
  target,
  location,
  geoFilters,
  featuresDir,
  semanticMappings = null,
  metrics = null,
  initialGlobalData = null,
  autoLoad = true,
  onDemandHint = null,
  title = 'Explainable AI (XAI)',
  subtitle = null,
  onGlobalDataLoaded = null,
  accessToken = undefined,
}) {
  const [mode, setMode] = useState('shap_global');
  const [viewGranularity, setViewGranularity] = useState('individual'); // 'individual' | 'groups'
  const [sampleIndex, setSampleIndex] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const [globalData, setGlobalData] = useState(initialGlobalData);
  const [shapLocalData, setShapLocalData] = useState(null);
  const [limeLocalData, setLimeLocalData] = useState(null);

  const [narrativeLoading, setNarrativeLoading] = useState(false);
  const [narrativeError, setNarrativeError] = useState(null);
  const [narrativeData, setNarrativeData] = useState(null);

  const reqTokenRef = useRef(0);
  const autoLoadKeyRef = useRef(null);
  const contextKey = `${domain}::${datasetId || ''}::${model || ''}::${target || ''}::${location || ''}::${featuresDir || ''}`;
  const prevContextRef = useRef(contextKey);

  // Sync external initialGlobalData (e.g. native importances or cached global SHAP) when context changes
  useEffect(() => {
    if (prevContextRef.current !== contextKey) {
      prevContextRef.current = contextKey;
      reqTokenRef.current += 1;
      autoLoadKeyRef.current = null;
      setLoading(false);
      setGlobalData(initialGlobalData || null);
      setShapLocalData(null);
      setLimeLocalData(null);
      setNarrativeData(null);
      setNarrativeError(null);
      setError(null);
      setSampleIndex(0);
    } else if (initialGlobalData && !globalData) {
      setGlobalData(initialGlobalData);
    }
  }, [contextKey, initialGlobalData]);

  const normalizedModel = String(model || '').toLowerCase().trim();
  const isExplainable = ['random_forest', 'xgboost', 'trend_xgboost', 'lstm', 'cnn_lstm', 'hybrid'].includes(normalizedModel);
  const limeSupported = isLimeSupportedModel(normalizedModel);
  const isModeUnsupported = (mode === 'lime_local' || mode === 'compare') && !limeSupported;

  const activeLocalCount = shapLocalData?.sample_count ?? limeLocalData?.sample_count ?? globalData?.sample_count ?? null;

  const runExplanation = async (targetMode = mode, targetSample = sampleIndex) => {
    if (!isExplainable || !normalizedModel || !domain) return;
    if ((targetMode === 'lime_local' || targetMode === 'compare') && !limeSupported) {
      setError(null);
      return;
    }

    const token = ++reqTokenRef.current;
    setLoading(true);
    setError(null);
    setNarrativeData(null);
    setNarrativeError(null);

    const common = {
      domain,
      model: normalizedModel,
      datasetId,
      target,
      location: location || undefined,
      geoFilters,
      featuresDir,
      accessToken,
    };

    try {
      if (targetMode === 'shap_global') {
        const res = await explainForecast({ ...common, explanationType: 'global', method: 'shap' });
        if (token !== reqTokenRef.current) return;
        setGlobalData(res);
        if (typeof onGlobalDataLoaded === 'function') onGlobalDataLoaded(res);
      } else if (targetMode === 'shap_local') {
        const res = await explainForecast({
          ...common,
          explanationType: 'local',
          method: 'shap',
          sampleIndex: targetSample,
        });
        if (token !== reqTokenRef.current) return;
        setShapLocalData(res);
      } else if (targetMode === 'lime_local') {
        const res = await explainForecast({
          ...common,
          explanationType: 'local',
          method: 'lime',
          sampleIndex: targetSample,
        });
        if (token !== reqTokenRef.current) return;
        setLimeLocalData(res);
      } else if (targetMode === 'compare') {
        const [shapRes, limeRes] = await Promise.all([
          explainForecast({ ...common, explanationType: 'local', method: 'shap', sampleIndex: targetSample }),
          explainForecast({ ...common, explanationType: 'local', method: 'lime', sampleIndex: targetSample }),
        ]);
        if (token !== reqTokenRef.current) return;
        setShapLocalData(shapRes);
        setLimeLocalData(limeRes);
      }
    } catch (err) {
      if (token !== reqTokenRef.current) return;
      setError(err.message || 'Explainability request failed.');
    } finally {
      if (token === reqTokenRef.current) setLoading(false);
    }
  };

  // Optional auto-load only when requested (deduplicated against React StrictMode double mounts)
  useEffect(() => {
    if (!autoLoad || !isExplainable || mode !== 'shap_global') return;
    if (globalData && !globalData.is_native) return;
    if (autoLoadKeyRef.current === contextKey) return;
    autoLoadKeyRef.current = contextKey;
    runExplanation('shap_global', 0);
  }, [autoLoad, contextKey]);

  const activePayload = useMemo(() => {
    if (mode === 'shap_global') return globalData;
    if (mode === 'shap_local') return shapLocalData;
    if (mode === 'lime_local') return limeLocalData;
    return shapLocalData || limeLocalData;
  }, [mode, globalData, shapLocalData, limeLocalData]);

  const isLocalMode = mode === 'shap_local' || mode === 'lime_local';

  const individualRows = useMemo(() => {
    if (!activePayload || mode === 'compare') return [];
    return normalizeAttributionRows(activePayload, {
      method: mode === 'lime_local' ? 'lime' : 'shap',
      isLocal: isLocalMode,
      semanticMappings,
    });
  }, [activePayload, mode, isLocalMode, semanticMappings]);

  const groupRows = useMemo(() => {
    return aggregateByFeatureGroup(individualRows, { signed: isLocalMode });
  }, [individualRows, isLocalMode]);

  const displayRows = viewGranularity === 'groups' ? groupRows : individualRows;
  const chartRows = displayRows.slice(0, viewGranularity === 'groups' ? 6 : 12);

  const comparison = useMemo(() => {
    if (mode !== 'compare' || !shapLocalData || !limeLocalData) return null;
    return compareShapAndLime(shapLocalData, limeLocalData, { semanticMappings, topN: 10 });
  }, [mode, shapLocalData, limeLocalData, semanticMappings]);

  const narrativeSelectionKey = `${contextKey}::${mode}::${viewGranularity}::${isLocalMode ? sampleIndex : 'global'}::${activePayload?.timestamp || ''}`;
  const narrativeSelectionKeyRef = useRef(narrativeSelectionKey);
  narrativeSelectionKeyRef.current = narrativeSelectionKey;

  // Invalidate any stale narrative whenever method, display mode, sample, dataset, or model changes.
  useEffect(() => {
    setNarrativeData(null);
    setNarrativeError(null);
  }, [narrativeSelectionKey]);

  const handleGenerateNarrative = async () => {
    const sourceRows = mode === 'compare'
      ? (comparison?.rows || []).map((r) => ({
          feature: r.feature,
          contribution: r.shapValue ?? r.limeValue ?? 0,
          importance: r.shapValue ?? r.limeValue ?? 0,
        }))
      : viewGranularity === 'groups'
        ? groupRows.map((r) => ({
            feature: r.group,
            importance: r.value,
            contribution: r.value,
            share_pct: r.sharePct,
            feature_count: r.featureCount,
            member_features: r.features,
          }))
        : individualRows.map((r) => ({
            feature: r.rawLabel || r.feature,
            contribution: r.value,
            importance: r.value,
            share_pct: r.sharePct,
          }));
    if (sourceRows.length === 0) return;

    const reqSelectionKey = narrativeSelectionKey;
    setNarrativeLoading(true);
    setNarrativeError(null);
    setNarrativeData(null);
    try {
      const res = await generateXaiNarrative({
        domain,
        model: normalizedModel,
        datasetId,
        datasetName: datasetName || datasetId,
        datasetHash: datasetHash || activePayload?.dataset_context?.dataset_hash,
        target: target || activePayload?.dataset_context?.target,
        method: mode === 'lime_local' ? 'lime' : 'shap',
        explanationType: mode === 'shap_global' ? 'global' : 'local',
        viewMode: mode === 'compare' ? 'individual' : viewGranularity,
        sampleIndex: mode === 'shap_global' ? undefined : sampleIndex,
        timestamp: activePayload?.timestamp,
        prediction: mode === 'shap_global' ? undefined : activePayload?.prediction,
        actualValue: mode === 'shap_global' ? undefined : activePayload?.actual_value,
        baseValue: mode === 'shap_local' ? activePayload?.base_value : undefined,
        intercept: mode === 'lime_local' ? activePayload?.intercept : undefined,
        features: sourceRows.slice(0, 10),
        metrics,
        accessToken,
      });
      // Guard against stale async responses after the user changed selection mid-flight.
      if (reqSelectionKey !== narrativeSelectionKeyRef.current) return;
      setNarrativeData(res);
    } catch (err) {
      if (reqSelectionKey !== narrativeSelectionKeyRef.current) return;
      const msg = String(err?.message || '');
      const isNetworkOrMissing = /failed to fetch|networkerror|404|not found/i.test(msg);
      setNarrativeError(
        isNetworkOrMissing
          ? 'AI Narrative service is unavailable at /api/v1/explainability/narrative. Please ensure the latest Flask backend is running (restart backend if it was started before Phase 2A).'
          : (msg || 'Unable to generate AI Narrative.'),
      );
    } finally {
      setNarrativeLoading(false);
    }
  };

  const handleModeChange = (nextMode) => {
    setMode(nextMode);
    setError(null);
    setNarrativeData(null);
    setNarrativeError(null);
    if (!isExplainable) return;
    if ((nextMode === 'lime_local' || nextMode === 'compare') && !limeSupported) return;
    if (nextMode === 'shap_global' && globalData && !globalData.is_native) return;
    if (nextMode === 'shap_local' && shapLocalData && shapLocalData.sample_index === sampleIndex) return;
    if (nextMode === 'lime_local' && limeLocalData && limeLocalData.sample_index === sampleIndex) return;
    if (nextMode === 'compare' && shapLocalData?.sample_index === sampleIndex && limeLocalData?.sample_index === sampleIndex) return;
    runExplanation(nextMode, sampleIndex);
  };

  const handleSampleStep = (nextIdx) => {
    const clamped = Math.max(0, activeLocalCount ? Math.min(activeLocalCount - 1, nextIdx) : nextIdx);
    setSampleIndex(clamped);
    if (!isModeUnsupported && mode !== 'shap_global') {
      runExplanation(mode, clamped);
    }
  };

  const renderDirectionBadge = (val) => {
    const num = Number(val);
    if (Number.isFinite(num) && num > 1e-12) {
      return (
        <span style={{ ...STYLES.badge('success'), display: 'inline-flex', alignItems: 'center', gap: 3 }}>
          <ArrowUpRight size={11} /> ▲ Pushes Higher
        </span>
      );
    }
    if (Number.isFinite(num) && num < -1e-12) {
      return (
        <span style={{ ...STYLES.badge('danger'), display: 'inline-flex', alignItems: 'center', gap: 3 }}>
          <ArrowDownRight size={11} /> ▼ Pushes Lower
        </span>
      );
    }
    return (
      <span style={{ ...STYLES.badge('secondary'), display: 'inline-flex', alignItems: 'center', gap: 3 }}>
        <Minus size={11} /> Neutral
      </span>
    );
  };

  return (
    <div style={{ ...STYLES.card, fontFamily: THEME.font.sans }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 12, marginBottom: 16 }}>
        <div>
          <h3 style={{ margin: 0, fontSize: 16, fontWeight: 700, color: THEME.text.primary }}>
            {title}
          </h3>
          <p style={{ margin: '3px 0 0', fontSize: 12, color: THEME.text.secondary }}>
            {subtitle || (
              mode === 'shap_global'
                ? (globalData?.is_native
                  ? 'Model-native feature importances shown. Compute detailed SHAP on demand.'
                  : 'Mean |SHAP value| — higher magnitude indicates stronger global influence on predictions.')
                : mode === 'shap_local'
                  ? 'Signed Shapley contributions showing which features push this specific prediction up or down.'
                  : mode === 'lime_local'
                    ? 'Local linear surrogate approximations showing directional feature rule weights for this sample.'
                    : 'Side-by-side comparison of SHAP and LIME local attributions on the exact same dataset, model, and sample.'
            )}
          </p>
        </div>

        {isExplainable && !isModeUnsupported && (
          <button
            type="button"
            onClick={() => runExplanation(mode, sampleIndex)}
            disabled={loading}
            style={{ ...STYLES.btnSecondary, fontSize: 12, padding: '6px 12px' }}
          >
            <RefreshCw size={13} />
            <span>
              {loading
                ? 'Computing...'
                : mode === 'shap_global'
                  ? (globalData?.is_native ? 'Compute Detailed SHAP' : 'Compute SHAP Global')
                  : mode === 'compare'
                    ? 'Recompute Comparison'
                    : 'Recompute'}
            </span>
          </button>
        )}
      </div>

      {/* Mode Tabs + Individual/Groups Toggle */}
      {isExplainable && (
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 16, paddingBottom: 12, borderBottom: `1px solid ${THEME.bg.borderSubtle}` }}>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {MODE_OPTIONS.map((opt) => {
              const active = mode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => handleModeChange(opt.id)}
                  style={{
                    background: active ? THEME.accent.primarySubtle : THEME.bg.surfaceSubtle,
                    border: `1px solid ${active ? THEME.accent.primaryBorder : THEME.bg.borderSubtle}`,
                    color: active ? THEME.accent.primaryLight : THEME.text.secondary,
                    borderRadius: THEME.radius.md,
                    padding: '6px 12px',
                    fontSize: 12,
                    fontWeight: active ? 600 : 500,
                    cursor: 'pointer',
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 6,
                  }}
                >
                  {opt.id === 'compare' && <Scale size={12} />}
                  <span>{opt.label}</span>
                </button>
              );
            })}
          </div>

          {mode !== 'compare' && (
            <div style={{ display: 'flex', gap: 4, background: THEME.bg.surfaceSubtle, padding: 3, borderRadius: THEME.radius.md, border: `1px solid ${THEME.bg.borderSubtle}` }}>
              <button
                type="button"
                onClick={() => setViewGranularity('individual')}
                style={{
                  background: viewGranularity === 'individual' ? THEME.bg.surfaceHover : 'transparent',
                  color: viewGranularity === 'individual' ? THEME.text.primary : THEME.text.muted,
                  border: 'none',
                  borderRadius: THEME.radius.sm,
                  padding: '4px 10px',
                  fontSize: 11,
                  fontWeight: 600,
                  cursor: 'pointer',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 4,
                }}
              >
                <List size={12} /> Individual Features
              </button>
              <button
                type="button"
                onClick={() => setViewGranularity('groups')}
                style={{
                  background: viewGranularity === 'groups' ? THEME.bg.surfaceHover : 'transparent',
                  color: viewGranularity === 'groups' ? THEME.text.primary : THEME.text.muted,
                  border: 'none',
                  borderRadius: THEME.radius.sm,
                  padding: '4px 10px',
                  fontSize: 11,
                  fontWeight: 600,
                  cursor: 'pointer',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 4,
                }}
              >
                <Layers size={12} /> Feature Groups
              </button>
            </div>
          )}
        </div>
      )}

      {/* Local Sample Selector */}
      {isExplainable && !isModeUnsupported && mode !== 'shap_global' && (
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 12, marginBottom: 16, padding: '10px 14px', borderRadius: THEME.radius.md, background: THEME.bg.surfaceSubtle, border: `1px solid ${THEME.bg.borderSubtle}`, fontSize: 12 }}>
          <span style={{ color: THEME.text.muted, fontWeight: 600 }}>Validation Sample</span>
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
            <button
              type="button"
              disabled={loading || sampleIndex <= 0}
              onClick={() => handleSampleStep(sampleIndex - 1)}
              style={{ ...STYLES.btnSecondary, padding: '4px 6px' }}
              aria-label="Previous sample"
            >
              <ChevronLeft size={14} />
            </button>
            <input
              type="number"
              min={0}
              max={activeLocalCount ? activeLocalCount - 1 : undefined}
              value={sampleIndex}
              onChange={(e) => setSampleIndex(Math.max(0, Number.parseInt(e.target.value || '0', 10) || 0))}
              onBlur={() => handleSampleStep(sampleIndex)}
              onKeyDown={(e) => { if (e.key === 'Enter') handleSampleStep(sampleIndex); }}
              style={{ ...STYLES.input, width: 72, padding: '4px 8px', textAlign: 'center', fontFamily: THEME.font.mono }}
            />
            <button
              type="button"
              disabled={loading || (activeLocalCount !== null && sampleIndex >= activeLocalCount - 1)}
              onClick={() => handleSampleStep(sampleIndex + 1)}
              style={{ ...STYLES.btnSecondary, padding: '4px 6px' }}
              aria-label="Next sample"
            >
              <ChevronRight size={14} />
            </button>
          </div>
          {activeLocalCount !== null && (
            <span style={{ color: THEME.text.muted }}>of {activeLocalCount} rows</span>
          )}
          {activePayload?.actual_value !== undefined && activePayload?.actual_value !== null && (
            <span style={{ color: THEME.text.secondary }}>
              Actual: <strong style={{ color: THEME.text.primary }}>{formatXaiNumber(activePayload.actual_value, 2)}</strong>
            </span>
          )}
          {activePayload?.prediction !== undefined && activePayload?.prediction !== null && (
            <span style={{ color: THEME.text.secondary }}>
              Predicted: <strong style={{ color: THEME.accent.primaryLight }}>{formatXaiNumber(activePayload.prediction, 2)}</strong>
            </span>
          )}
          {mode === 'shap_local' && activePayload?.base_value !== undefined && (
            <span style={{ color: THEME.text.muted }}>
              Base: <strong style={{ color: THEME.text.primary }}>{formatXaiNumber(activePayload.base_value, 2)}</strong>
            </span>
          )}
        </div>
      )}

      {/* Unsupported Model Guard */}
      {!isExplainable ? (
        <div style={{ padding: 20, background: THEME.bg.surfaceSubtle, borderRadius: THEME.radius.lg, border: `1px solid ${THEME.bg.border}`, color: THEME.text.secondary, fontSize: 13 }}>
          Feature explainability is available for <strong style={{ color: THEME.accent.primaryLight }}>Random Forest</strong>, <strong style={{ color: THEME.accent.primaryLight }}>XGBoost</strong>, <strong style={{ color: THEME.accent.primaryLight }}>Trend XGBoost</strong>, and <strong style={{ color: THEME.accent.primaryLight }}>Hybrid</strong> models (and global attribution for LSTM/CNN-LSTM where supported). Switch to one of these models to inspect feature drivers.
        </div>
      ) : isModeUnsupported ? (
        <div style={{ display: 'flex', alignItems: 'flex-start', gap: 10, padding: 16, borderRadius: THEME.radius.lg, background: THEME.semantic.warningBg, border: `1px solid ${THEME.semantic.warningBorder}`, color: THEME.text.primary, fontSize: 13 }}>
          <Info size={18} style={{ color: THEME.semantic.warning, flexShrink: 0, marginTop: 1 }} />
          <div>
            <div style={{ fontWeight: 600, marginBottom: 4 }}>
              {mode === 'compare' ? 'SHAP vs LIME' : 'LIME Local'} is unavailable for {normalizedModel.replace(/_/g, ' ')}
            </div>
            <div style={{ color: THEME.text.secondary, fontSize: 12 }}>
              LIME local surrogate explanations are supported for <strong>Random Forest</strong>, <strong>XGBoost</strong>, and <strong>Trend XGBoost</strong> only. No fabricated values are displayed. Use <strong>SHAP Global</strong> or <strong>SHAP Local Waterfall</strong> for this model.
            </div>
          </div>
        </div>
      ) : loading ? (
        <div style={{ height: 220, display: 'flex', alignItems: 'center', justifyContent: 'center', color: THEME.text.secondary, fontSize: 13 }}>
          Computing {mode === 'compare' ? 'SHAP and LIME attributions' : mode === 'lime_local' ? 'LIME local approximation' : 'SHAP attributions'}...
        </div>
      ) : error ? (
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: 14, borderRadius: THEME.radius.md, background: THEME.semantic.dangerBg, border: `1px solid ${THEME.semantic.dangerBorder}`, color: THEME.semantic.danger, fontSize: 13 }}>
          <AlertCircle size={16} /> <span>{error}</span>
        </div>
      ) : mode === 'compare' ? (
        comparison ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            {/* Summary agreement strip */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: 10 }}>
              <div style={{ ...STYLES.cardSubtle, padding: 12 }}>
                <div style={{ fontSize: 11, color: THEME.text.muted, textTransform: 'uppercase' }}>Top-Feature Overlap</div>
                <div style={{ fontSize: 18, fontWeight: 700, color: THEME.text.primary, marginTop: 2 }}>
                  {comparison.overlapCount}/{comparison.topPoolSize}
                  {comparison.overlapPct !== null && (
                    <span style={{ fontSize: 12, color: THEME.accent.primaryLight, marginLeft: 6 }}>
                      ({comparison.overlapPct.toFixed(0)}%)
                    </span>
                  )}
                </div>
              </div>
              <div style={{ ...STYLES.cardSubtle, padding: 12 }}>
                <div style={{ fontSize: 11, color: THEME.text.muted, textTransform: 'uppercase' }}>Directional Agreement</div>
                <div style={{ fontSize: 18, fontWeight: 700, color: THEME.text.primary, marginTop: 2 }}>
                  {comparison.directionMatchPct !== null ? `${comparison.directionMatchPct.toFixed(0)}%` : 'N/A'}
                  <span style={{ fontSize: 11, color: THEME.text.muted, marginLeft: 6 }}>({comparison.sharedCount} shared)</span>
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '10px 12px', borderRadius: THEME.radius.md, background: THEME.semantic.infoBg, border: `1px solid ${THEME.semantic.infoBorder}`, fontSize: 12, color: THEME.text.secondary }}>
              <Info size={14} style={{ color: THEME.semantic.info, flexShrink: 0 }} />
              <span>{comparison.scaleNote}</span>
            </div>

            {/* Comparison Table */}
            <div style={{ overflowX: 'auto' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                <thead>
                  <tr style={{ borderBottom: `1px solid ${THEME.bg.border}`, color: THEME.text.muted, textAlign: 'left' }}>
                    <th style={{ padding: '8px 10px' }}>Feature</th>
                    <th style={{ padding: '8px 10px' }}>Group</th>
                    <th style={{ padding: '8px 10px', textAlign: 'right' }}>SHAP Local</th>
                    <th style={{ padding: '8px 10px' }}>SHAP Dir</th>
                    <th style={{ padding: '8px 10px', textAlign: 'right' }}>LIME Weight</th>
                    <th style={{ padding: '8px 10px' }}>LIME Dir</th>
                    <th style={{ padding: '8px 10px' }}>Agreement</th>
                  </tr>
                </thead>
                <tbody>
                  {comparison.rows.map((row) => (
                    <tr key={row.feature} style={{ borderBottom: `1px solid ${THEME.bg.borderSubtle}` }}>
                      <td style={{ padding: '8px 10px', color: THEME.text.primary, fontWeight: 600 }}>
                        {row.displayName}
                        {row.limeRule && <div style={{ fontSize: 10, color: THEME.text.muted, fontFamily: THEME.font.mono }}>{row.limeRule}</div>}
                      </td>
                      <td style={{ padding: '8px 10px' }}>
                        <span style={{ fontSize: 10, fontWeight: 600, padding: '2px 7px', borderRadius: 999, color: FEATURE_GROUP_COLORS[row.group] || THEME.text.secondary, background: `${FEATURE_GROUP_COLORS[row.group] || '#64748B'}18` }}>
                          {row.group}
                        </span>
                      </td>
                      <td style={{ padding: '8px 10px', textAlign: 'right', fontFamily: THEME.font.mono, color: row.shapValue === null ? THEME.text.muted : row.shapValue >= 0 ? THEME.semantic.success : THEME.semantic.danger }}>
                        {row.shapValue === null ? '—' : `${row.shapValue >= 0 ? '+' : ''}${formatXaiNumber(row.shapValue)}`}
                      </td>
                      <td style={{ padding: '8px 10px' }}>{row.shapValue === null ? '—' : renderDirectionBadge(row.shapValue, true)}</td>
                      <td style={{ padding: '8px 10px', textAlign: 'right', fontFamily: THEME.font.mono, color: row.limeValue === null ? THEME.text.muted : row.limeValue >= 0 ? THEME.semantic.success : THEME.semantic.danger }}>
                        {row.limeValue === null ? '—' : `${row.limeValue >= 0 ? '+' : ''}${formatXaiNumber(row.limeValue)}`}
                      </td>
                      <td style={{ padding: '8px 10px' }}>{row.limeValue === null ? '—' : renderDirectionBadge(row.limeValue, true)}</td>
                      <td style={{ padding: '8px 10px' }}>
                        {row.directionMatch === null
                          ? <span style={{ color: THEME.text.muted }}>Single method</span>
                          : row.directionMatch
                            ? <span style={STYLES.badge('success')}>Aligned</span>
                            : <span style={STYLES.badge('warning')}>Divergent</span>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <div style={{ padding: '24px 0', textAlign: 'center', color: THEME.text.muted, fontSize: 13 }}>
            Click <strong>Recompute Comparison</strong> to run SHAP Local and LIME Local on validation sample #{sampleIndex}.
          </div>
        )
      ) : activePayload && displayRows.length > 0 ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          {/* Context badges */}
          <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center', fontSize: 12, color: THEME.text.secondary }}>
            <span>Model: <strong style={{ color: THEME.text.primary, textTransform: 'capitalize' }}>{normalizedModel.replace(/_/g, ' ')}</strong></span>
            <span>Method: <strong style={{ color: THEME.text.primary }}>{mode === 'lime_local' ? 'LIME' : 'SHAP'}</strong></span>
            <span>Scope: <strong style={{ color: THEME.text.primary }}>{isLocalMode ? `Local (sample #${activePayload.sample_index ?? sampleIndex})` : 'Global'}</strong></span>
            {activePayload.dataset_context?.dataset_id && (
              <span style={{ fontSize: 11, fontFamily: THEME.font.mono, color: THEME.semantic.success, background: THEME.semantic.successBg, padding: '2px 8px', borderRadius: 6, border: `1px solid ${THEME.semantic.successBorder}` }}>
                {activePayload.dataset_context.dataset_id}
                {activePayload.dataset_context.dataset_hash ? ` (#${activePayload.dataset_context.dataset_hash})` : ''}
              </span>
            )}
          </div>

          {/* Chart: Diverging signed bar chart for local, horizontal bar chart for global */}
          <ResponsiveContainer width="100%" height={Math.max(240, chartRows.length * 32)}>
            <BarChart
              layout="vertical"
              data={chartRows}
              margin={{ top: 6, right: 28, left: 145, bottom: 6 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke={THEME.bg.borderSubtle} horizontal={false} />
              <XAxis type="number" tick={{ fill: THEME.text.muted, fontSize: 11 }} />
              <YAxis
                type="category"
                dataKey="displayName"
                width={138}
                tick={{ fill: THEME.text.primary, fontSize: 11 }}
              />
              {isLocalMode && <ReferenceLine x={0} stroke={THEME.text.muted} strokeWidth={1} />}
              <Tooltip
                contentStyle={STYLES.chartTooltip}
                formatter={(val) => [
                  isLocalMode ? `${Number(val) >= 0 ? '+' : ''}${formatXaiNumber(val)}` : formatXaiNumber(val),
                  isLocalMode ? (mode === 'lime_local' ? 'LIME Weight' : 'Signed SHAP') : (activePayload?.is_native ? 'Importance' : 'Mean |SHAP|'),
                ]}
              />
              <Bar dataKey="value" radius={isLocalMode ? [4, 4, 4, 4] : [0, 4, 4, 0]}>
                {chartRows.map((entry, idx) => (
                  <Cell
                    key={`${entry.feature}-${idx}`}
                    fill={isLocalMode
                      ? (entry.value >= 0 ? THEME.semantic.success : THEME.semantic.danger)
                      : (viewGranularity === 'groups'
                        ? (FEATURE_GROUP_COLORS[entry.group] || THEME.accent.primary)
                        : (idx < 3 ? THEME.accent.primaryLight : THEME.accent.primary))}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>

          {/* Detailed Attribution Table */}
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
              <thead>
                <tr style={{ borderBottom: `1px solid ${THEME.bg.border}`, color: THEME.text.muted, textAlign: 'left' }}>
                  <th style={{ padding: '8px 10px' }}>{viewGranularity === 'groups' ? 'Feature Group' : 'Feature / Rule'}</th>
                  <th style={{ padding: '8px 10px' }}>{viewGranularity === 'groups' ? 'Features Included' : 'Group'}</th>
                  {viewGranularity === 'individual' && isLocalMode && (
                    <th style={{ padding: '8px 10px', textAlign: 'right' }}>Value</th>
                  )}
                  <th style={{ padding: '8px 10px', textAlign: 'right' }}>{isLocalMode ? 'Contribution' : 'Importance'}</th>
                  <th style={{ padding: '8px 10px' }}>{isLocalMode ? 'Direction' : 'Relative Importance'}</th>
                  {isLocalMode && (
                    <th style={{ padding: '8px 10px', textAlign: 'right' }}>Share</th>
                  )}
                </tr>
              </thead>
              <tbody>
                {displayRows.slice(0, 15).map((row) => (
                  <tr key={row.rawLabel || row.feature} style={{ borderBottom: `1px solid ${THEME.bg.borderSubtle}` }}>
                    <td style={{ padding: '8px 10px', color: THEME.text.primary, fontWeight: 600 }}>
                      {row.displayName}
                    </td>
                    <td style={{ padding: '8px 10px' }}>
                      {viewGranularity === 'groups' ? (
                        <span style={{ color: THEME.text.secondary }}>
                          {row.featureCount} ({row.features.slice(0, 3).join(', ')}{row.features.length > 3 ? '…' : ''})
                        </span>
                      ) : (
                        <span style={{ fontSize: 10, fontWeight: 600, padding: '2px 7px', borderRadius: 999, color: FEATURE_GROUP_COLORS[row.group] || THEME.text.secondary, background: `${FEATURE_GROUP_COLORS[row.group] || '#64748B'}18` }}>
                          {row.group}
                        </span>
                      )}
                    </td>
                    {viewGranularity === 'individual' && isLocalMode && (
                      <td style={{ padding: '8px 10px', textAlign: 'right', fontFamily: THEME.font.mono, color: THEME.text.secondary }}>
                        {row.featureValue === null || row.featureValue === undefined ? '—' : formatXaiNumber(row.featureValue, 2)}
                      </td>
                    )}
                    <td style={{ padding: '8px 10px', textAlign: 'right', fontFamily: THEME.font.mono, color: isLocalMode ? (row.value >= 0 ? THEME.semantic.success : THEME.semantic.danger) : THEME.text.primary }}>
                      {isLocalMode ? `${row.value >= 0 ? '+' : ''}${formatXaiNumber(row.value)}` : formatXaiNumber(row.value)}
                    </td>
                    <td style={{ padding: '8px 10px' }}>
                      {isLocalMode ? (
                        renderDirectionBadge(row.value)
                      ) : (
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 110 }}>
                          <div style={{ flex: 1, height: 6, borderRadius: 999, background: THEME.bg.borderSubtle, overflow: 'hidden' }}>
                            <div style={{ width: `${Math.min(100, Math.max(0, row.sharePct))}%`, height: '100%', background: viewGranularity === 'groups' ? (FEATURE_GROUP_COLORS[row.group] || THEME.accent.primaryLight) : THEME.accent.primaryLight, borderRadius: 999 }} />
                          </div>
                          <span style={{ fontFamily: THEME.font.mono, color: THEME.text.secondary, minWidth: 42, textAlign: 'right' }}>
                            {row.sharePct.toFixed(1)}%
                          </span>
                        </div>
                      )}
                    </td>
                    {isLocalMode && (
                      <td style={{ padding: '8px 10px', textAlign: 'right', fontFamily: THEME.font.mono, color: THEME.text.secondary }}>
                        {row.sharePct.toFixed(1)}%
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <div style={{ padding: '24px 0', textAlign: 'center', color: THEME.text.muted, fontSize: 13 }}>
          {onDemandHint || 'Select an attribution method or click Compute to inspect model feature drivers.'}
        </div>
      )}

      {/* Polished AI Explanation & AI Narrative Panel */}
      {isExplainable && !isModeUnsupported && (activePayload || comparison) && (
        <div style={{ marginTop: 20, padding: 16, borderRadius: THEME.radius.lg, background: THEME.bg.surfaceSubtle, border: `1px solid ${THEME.accent.primaryBorder}` }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Sparkles size={15} style={{ color: THEME.accent.primaryLight }} />
              <span style={{ fontSize: 12, fontWeight: 700, color: THEME.accent.primaryLight, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                AI Explanation
              </span>
            </div>
            <button
              type="button"
              onClick={handleGenerateNarrative}
              disabled={narrativeLoading || (mode === 'compare' ? !comparison : individualRows.length === 0)}
              style={{ ...STYLES.btnPrimary, fontSize: 12, padding: '6px 12px' }}
            >
              <Sparkles size={12} />
              <span>{narrativeLoading ? 'Generating Narrative...' : (narrativeData ? 'Regenerate AI Narrative' : 'Generate AI Narrative')}</span>
            </button>
          </div>

          {narrativeError ? (
            <div style={{ display: 'flex', alignItems: 'flex-start', gap: 8, padding: '10px 12px', borderRadius: THEME.radius.md, background: THEME.semantic.dangerBg, border: `1px solid ${THEME.semantic.dangerBorder}`, color: THEME.semantic.danger, fontSize: 12, lineHeight: 1.5 }}>
              <AlertCircle size={14} style={{ flexShrink: 0, marginTop: 2 }} />
              <span>{narrativeError}</span>
            </div>
          ) : narrativeData?.explanation ? (
            <div style={{ fontSize: 13, color: THEME.text.primary, lineHeight: 1.65, whiteSpace: 'pre-line' }}>
              {stripTimestampsForDisplay(narrativeData.explanation)}
            </div>
          ) : activePayload?.natural_language_explanation ? (() => {
            const rawNl = String(activePayload.natural_language_explanation);
            const hasLegacyGlobalDirection = mode === 'shap_global' && /positive contribution|negative contribution|plays an important predictive role/i.test(rawNl);
            const safeNl = hasLegacyGlobalDirection && displayRows.length > 0
              ? `Global SHAP for ${normalizedModel.replace(/_/g, ' ')} measures overall feature influence across evaluated samples (magnitude only, not direction). Most influential ${viewGranularity === 'groups' ? 'groups' : 'features'}: ${displayRows.slice(0, 3).map((r) => `${r.displayName} (${r.sharePct.toFixed(1)}%)`).join(', ')}.`
              : stripTimestampsForDisplay(rawNl);
            return (
              <div style={{ fontSize: 13, color: THEME.text.secondary, lineHeight: 1.6 }}>
                {safeNl}
                <div style={{ fontSize: 11, color: THEME.text.muted, marginTop: 6 }}>
                  Grounded deterministic summary. Click <strong>Generate AI Narrative</strong> for an expanded narrative computed directly from these attribution values without rerunning forecasting.
                </div>
              </div>
            );
          })() : (
            <div style={{ fontSize: 12, color: THEME.text.muted }}>
              Click <strong>Generate AI Narrative</strong> to summarize the top attribution drivers directly from the values above without rerunning forecasting.
            </div>
          )}
        </div>
      )}
    </div>
  );
}

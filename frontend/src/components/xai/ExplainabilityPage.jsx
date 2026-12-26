// SmartXSense: Explainability (XAI) Page
// Refactored with minimalist SaaS styling, Lucide icons, and unified design tokens.

import React, { useState } from 'react';
import {
  BarChart, Bar, Cell, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts';
import { Sparkles, Layers, Cpu, HelpCircle, AlertCircle } from 'lucide-react';
import { explainForecast, DOMAIN_FEATURE_ARTIFACTS } from '../../services/mlApi';
import { THEME, STYLES } from '../../styles/theme';

const formatFeature = (name) => String(name || '')
  .replace(/_/g, ' ')
  .replace(/\b\w/g, (c) => c.toUpperCase());

export default function ExplainabilityPage() {
  const [domain, setDomain] = useState('retail');
  const [model, setModel] = useState('random_forest');
  const [method, setMethod] = useState('shap');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [data, setData] = useState(null);

  const runExplain = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await explainForecast({
        domain,
        model,
        featuresDir: DOMAIN_FEATURE_ARTIFACTS[domain],
        explanationType: method === 'lime' ? 'local' : 'global',
        method,
      });
      setData(res);
    } catch (err) {
      setError(err.message || 'Explainability request failed.');
      setData(null);
    } finally {
      setLoading(false);
    }
  };

  const importances = (() => {
    if (!data) return [];
    if (Array.isArray(data.features)) {
      return data.features.map((item) => ({
        feature: formatFeature(item.feature || item.name),
        importance: Math.abs(Number(item.importance ?? item.shap_value ?? item.value ?? 0)),
      }));
    }
    if (data.feature_importance) {
      return Object.entries(data.feature_importance).map(([feature, importance]) => ({
        feature: formatFeature(feature),
        importance: Math.abs(Number(importance)),
      }));
    }
    if (Array.isArray(data.feature_importances)) {
      return data.feature_importances.map((item) => ({
        feature: formatFeature(item.feature),
        importance: Math.abs(Number(item.importance)),
      }));
    }
    if (Array.isArray(data.feature_attributions)) {
      return data.feature_attributions.map((item) => ({
        feature: formatFeature(item.rule || item.feature),
        importance: Math.abs(Number(item.weight ?? item.importance)),
      }));
    }
    return [];
  })();

  const top = importances.slice(0, 12);
  const explanationSummary = top.length
    ? `${top[0].feature} exhibited the strongest model influence${top.length > 1 ? `, followed by ${top.slice(1, 3).map((item) => item.feature).join(' and ')}` : ''}. These attributes show the highest statistical importance for this ${method.toUpperCase()} attribution.`
    : null;

  return (
    <div style={{ fontFamily: THEME.font.sans }}>
      {/* Page Header */}
      <div style={{ marginBottom: 24 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <h1 style={{ margin: 0, fontSize: 22, fontWeight: 700, color: THEME.text.primary, letterSpacing: '-0.02em' }}>
            Model Explainability &amp; Attribution
          </h1>
          <span style={STYLES.badge('info')}>XAI Pipeline</span>
        </div>
        <p style={{ margin: '4px 0 0', fontSize: 13, color: THEME.text.secondary }}>
          Global SHAP summary distributions and local LIME approximations computed directly from live model artifacts.
        </p>
      </div>

      {/* Control Configuration Card */}
      <div style={{ ...STYLES.card, marginBottom: 20 }}>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 14 }}>
          <div>
            <label style={{ display: 'block', fontSize: 11, fontWeight: 600, color: THEME.text.muted, marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Domain
            </label>
            <select
              value={domain}
              onChange={(e) => setDomain(e.target.value)}
              style={{ width: '100%', ...STYLES.select }}
            >
              <option value="retail">Retail Demand</option>
              <option value="electricity">Electricity Grid</option>
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: 11, fontWeight: 600, color: THEME.text.muted, marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Model Architecture
            </label>
            <select
              value={model}
              onChange={(e) => setModel(e.target.value)}
              style={{ width: '100%', ...STYLES.select }}
            >
              <option value="random_forest">Random Forest</option>
              <option value="xgboost">XGBoost</option>
              <option value="lstm">LSTM (Neural)</option>
              <option value="hybrid">Hybrid (Ensemble)</option>
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: 11, fontWeight: 600, color: THEME.text.muted, marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Attribution Method
            </label>
            <select
              value={method}
              onChange={(e) => setMethod(e.target.value)}
              style={{ width: '100%', ...STYLES.select }}
            >
              <option value="shap">SHAP (Global distribution)</option>
              <option value="lime">LIME (Local sample)</option>
            </select>
          </div>

          <div style={{ display: 'flex', alignItems: 'flex-end' }}>
            <button
              type="button"
              onClick={runExplain}
              disabled={loading}
              style={{ width: '100%', ...STYLES.btnPrimary, justifyContent: 'center', padding: '10px 16px' }}
            >
              <Sparkles size={14} />
              <span>{loading ? 'Computing Attribution...' : 'Generate Attribution'}</span>
            </button>
          </div>
        </div>
      </div>

      {error && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, background: THEME.semantic.dangerBg, border: `1px solid ${THEME.semantic.dangerBorder}`, borderRadius: THEME.radius.md, padding: 14, color: THEME.semantic.danger, marginBottom: 20 }}>
          <AlertCircle size={18} style={{ flexShrink: 0 }} />
          <span style={{ fontSize: 13 }}>{error}</span>
        </div>
      )}

      {!data && !loading && !error && (
        <div style={{ ...STYLES.cardSubtle, textAlign: 'center', padding: '36px 20px', color: THEME.text.muted, fontSize: 13 }}>
          Select domain, model family, and attribution method above to compute live feature importance from model artifacts.
        </div>
      )}

      {data && (
        <div style={STYLES.card}>
          {/* Metadata badges row */}
          <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center', paddingBottom: 16, borderBottom: `1px solid ${THEME.bg.borderSubtle}`, marginBottom: 20, fontSize: 12 }}>
            <span style={{ color: THEME.text.muted }}>Model: <strong style={{ color: THEME.text.primary, textTransform: 'capitalize' }}>{String(data.model || model).replace(/_/g, ' ')}</strong></span>
            <span style={{ color: THEME.text.muted }}>Method: <strong style={{ color: THEME.text.primary, textTransform: 'uppercase' }}>{data.method || method}</strong></span>
            <span style={{ color: THEME.text.muted }}>Scope: <strong style={{ color: THEME.text.primary, textTransform: 'capitalize' }}>{data.explanation_type || (method === 'lime' ? 'local' : 'global')}</strong></span>
            <span style={{ color: THEME.text.muted }}>Domain: <strong style={{ color: THEME.text.primary, textTransform: 'capitalize' }}>{data.domain || domain}</strong></span>
          </div>

          {top.length === 0 ? (
            <div style={{ color: THEME.text.muted, fontSize: 13, padding: '24px 0', textAlign: 'center' }}>
              No feature importances returned for this configuration.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height={Math.max(280, top.length * 30)}>
              <BarChart layout="vertical" data={top} margin={{ top: 8, right: 20, left: 130, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={THEME.bg.borderSubtle} horizontal={false} />
                <XAxis type="number" tick={{ fill: THEME.text.muted, fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={120} tick={{ fill: THEME.text.primary, fontSize: 11 }} />
                <Tooltip contentStyle={STYLES.chartTooltip} />
                <Bar dataKey="importance" name={method === 'lime' ? 'Local attribution' : 'Mean |SHAP|'} radius={[0, 4, 4, 0]}>
                  {top.map((_, i) => (
                    <Cell key={i} fill={i < 3 ? THEME.accent.primaryLight : THEME.accent.primary} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}

          {explanationSummary && (
            <div style={{ marginTop: 20, padding: 14, borderRadius: THEME.radius.md, background: THEME.bg.surfaceSubtle, border: `1px solid ${THEME.bg.borderSubtle}`, fontSize: 13, lineHeight: 1.6 }}>
              <div style={{ fontWeight: 600, color: THEME.accent.primaryLight, fontSize: 11, letterSpacing: '0.04em', textTransform: 'uppercase', marginBottom: 4 }}>
                Attribution Narrative
              </div>
              <div style={{ color: THEME.text.primary }}>{explanationSummary}</div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// SmartXSense: Overview Dashboard
// Refactored with minimalist SaaS styling, Lucide icons, and unified design tokens.

import React, { useEffect, useRef, useState } from 'react';
import {
  TrendingUp,
  Layers,
  Cpu,
  Activity,
  Percent,
  Calendar,
  RefreshCw,
  ArrowRight,
  Clock,
  CheckCircle2,
  AlertCircle,
} from 'lucide-react';
import { fetchDashboardSummary } from '../../services/mlApi';
import { THEME, STYLES } from '../../styles/theme';

const formatMape = (val) => {
  if (val === undefined || val === null || Number.isNaN(Number(val))) return '—';
  const num = Number(val);
  const pct = num < 50 ? num * 100 : num;
  return `${pct.toFixed(2)}%`;
};

const formatNumber = (val, decimals = 2) => {
  if (val === undefined || val === null || Number.isNaN(Number(val))) return '—';
  return Number(val).toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
};

const formatTime = (ts) => {
  if (!ts) return '—';
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return String(ts);
  return d.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
};

export default function OverviewDashboard({ onNavigate, selectedDomain = 'retail', onDomainChange } = {}) {
  const activeDomain = ['retail', 'electricity'].includes(String(selectedDomain || '').toLowerCase())
    ? String(selectedDomain).toLowerCase()
    : 'retail';
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [data, setData] = useState(null);
  const reqTokenRef = useRef(0);

  const load = async (targetDomain = activeDomain) => {
    const token = ++reqTokenRef.current;
    setLoading(true);
    setError(null);
    try {
      const res = await fetchDashboardSummary({ recentLimit: 10, domain: targetDomain });
      if (token !== reqTokenRef.current) return;
      setData(res);
    } catch (err) {
      if (token !== reqTokenRef.current) return;
      setError(err.message || 'Unable to load dashboard summary.');
    } finally {
      if (token === reqTokenRef.current) setLoading(false);
    }
  };

  useEffect(() => {
    load(activeDomain);
  }, [activeDomain]);

  const handleDomainSelect = (nextDomain) => {
    if (nextDomain === activeDomain) return;
    if (typeof onDomainChange === 'function') {
      onDomainChange(nextDomain);
    }
  };

  const latest = data?.latest_forecast;
  const metrics = data?.latest_metrics || {};
  const domainDist = data?.domain_distribution || {};
  const overallTotal = data?.overall_total_runs ?? Object.values(domainDist).reduce((sum, n) => sum + Number(n || 0), 0);
  const horizonUnit = activeDomain === 'electricity' ? 'h' : 'd';

  return (
    <div style={{ fontFamily: THEME.font.sans }}>
      {/* Page Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 24, flexWrap: 'wrap' }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 22, fontWeight: 700, color: THEME.text.primary, letterSpacing: '-0.02em' }}>
            System Overview
          </h1>
          <p style={{ margin: '4px 0 0', fontSize: 13, color: THEME.text.secondary }}>
            Real-time telemetry and domain-synchronized execution summaries for {activeDomain === 'electricity' ? 'Electricity Load' : 'Retail Demand'}.
          </p>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', gap: 4, background: THEME.bg.surfaceSubtle, padding: 3, borderRadius: THEME.radius.md, border: `1px solid ${THEME.bg.borderSubtle}` }}>
            {[
              { id: 'retail', label: 'Retail Demand' },
              { id: 'electricity', label: 'Electricity Load' },
            ].map((opt) => {
              const isSelected = activeDomain === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => handleDomainSelect(opt.id)}
                  style={{
                    background: isSelected ? THEME.accent.primarySubtle : 'transparent',
                    border: `1px solid ${isSelected ? THEME.accent.primaryBorder : 'transparent'}`,
                    color: isSelected ? THEME.accent.primaryLight : THEME.text.secondary,
                    borderRadius: THEME.radius.sm,
                    padding: '5px 12px',
                    fontSize: 12,
                    fontWeight: isSelected ? 600 : 500,
                    cursor: 'pointer',
                    whiteSpace: 'nowrap',
                  }}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
          <button
            type="button"
            onClick={() => load(activeDomain)}
            disabled={loading}
            style={STYLES.btnSecondary}
          >
            <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
            <span>{loading ? 'Refreshing...' : 'Refresh'}</span>
          </button>
        </div>
      </div>

      {error && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, background: THEME.semantic.dangerBg, border: `1px solid ${THEME.semantic.dangerBorder}`, borderRadius: THEME.radius.md, padding: 14, color: THEME.semantic.danger, marginBottom: 20 }}>
          <AlertCircle size={18} style={{ flexShrink: 0 }} />
          <span style={{ fontSize: 13 }}>{error}</span>
        </div>
      )}

      {loading && !data && (
        <div style={{ color: THEME.text.secondary, padding: '32px 0', fontSize: 13 }}>Loading dashboard telemetry...</div>
      )}

      {data && (
        <>
          {/* Key Metrics Grid */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: 14, marginBottom: 20 }}>
            {[
              {
                label: 'Total Runs',
                value: Number(data.total_forecast_runs ?? 0).toLocaleString(),
                sub: `${Number(overallTotal).toLocaleString()} overall`,
                icon: TrendingUp,
              },
              {
                label: 'Active Domain',
                value: activeDomain === 'electricity' ? 'Electricity' : 'Retail',
                sub: data.latest_overall_domain
                  ? `Latest run: ${data.latest_overall_domain}`
                  : null,
                icon: Layers,
              },
              {
                label: 'Primary Model',
                value: (data.latest_model || '—').replace(/_/g, ' '),
                sub: data.latest_metrics_model && data.latest_metrics_model !== data.latest_model
                  ? `Metrics: ${String(data.latest_metrics_model).replace(/_/g, ' ')}`
                  : null,
                icon: Cpu,
              },
              {
                label: 'Latest RMSE',
                value: formatNumber(metrics.rmse),
                sub: data.latest_metrics_model ? String(data.latest_metrics_model).replace(/_/g, ' ') : null,
                icon: Activity,
              },
              {
                label: 'Latest MAPE',
                value: formatMape(metrics.mape),
                sub: data.latest_metrics_model ? String(data.latest_metrics_model).replace(/_/g, ' ') : null,
                icon: Percent,
              },
              {
                label: 'Future Horizons',
                value: data.future_forecast_runs ?? 0,
                sub: data.latest_horizon != null ? `Latest: ${data.latest_horizon}${horizonUnit}` : null,
                icon: Calendar,
              },
            ].map((card) => {
              const Icon = card.icon;
              return (
                <div
                  key={card.label}
                  style={{
                    background: THEME.bg.surface,
                    border: `1px solid ${THEME.bg.border}`,
                    borderRadius: THEME.radius.lg,
                    padding: '16px',
                    display: 'flex',
                    flexDirection: 'column',
                    justifyContent: 'space-between',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span style={{ fontSize: 11, color: THEME.text.muted, textTransform: 'uppercase', fontWeight: 600, letterSpacing: '0.04em' }}>
                      {card.label}
                    </span>
                    <Icon size={14} style={{ color: THEME.text.muted }} />
                  </div>
                  <div style={{ marginTop: 10, fontSize: 20, fontWeight: 700, color: THEME.text.primary, fontFamily: THEME.font.mono, textTransform: 'capitalize' }}>
                    {card.value}
                  </div>
                  {card.sub && (
                    <div style={{ marginTop: 4, fontSize: 11, color: THEME.text.muted, textTransform: 'capitalize' }}>
                      {card.sub}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* Main 2-Column Content */}
          <div style={{ display: 'grid', gridTemplateColumns: '1.5fr 1fr', gap: 16, marginBottom: 20 }}>
            {/* Recent Forecast Runs Table Card */}
            <div style={{ background: THEME.bg.surface, border: `1px solid ${THEME.bg.border}`, borderRadius: THEME.radius.lg, padding: 20 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
                <div style={{ fontWeight: 600, fontSize: 14, color: THEME.text.primary }}>Recent Forecast Executions</div>
                <span style={{ fontSize: 11, color: THEME.text.muted }}>{(data.recent_runs || []).length} past runs</span>
              </div>
              {(data.recent_runs || []).length === 0 ? (
                <div style={{ color: THEME.text.muted, fontSize: 13, padding: '16px 0' }}>
                  No forecast runs recorded yet. Execute a forecast in the workspace to populate telemetry.
                </div>
              ) : (
                <div style={{ overflowX: 'auto' }}>
                  <table style={STYLES.table}>
                    <thead>
                      <tr>
                        <th style={STYLES.th}>Time</th>
                        <th style={STYLES.th}>Domain</th>
                        <th style={STYLES.th}>Model</th>
                        <th style={STYLES.th}>Type</th>
                        <th style={STYLES.th}>Horizon</th>
                        <th style={STYLES.th}>RMSE</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.recent_runs.map((run) => (
                        <tr key={run.run_id} style={{ borderBottom: `1px solid ${THEME.bg.borderSubtle}` }}>
                          <td style={{ ...STYLES.td, whiteSpace: 'nowrap', fontSize: 12, color: THEME.text.secondary }}>
                            {formatTime(run.timestamp)}
                          </td>
                          <td style={STYLES.td}>
                            <span style={{
                              padding: '2px 6px',
                              borderRadius: 4,
                              fontSize: 11,
                              fontWeight: 600,
                              background: run.domain === 'electricity' ? 'rgba(56, 189, 248, 0.1)' : 'rgba(2, 132, 199, 0.1)',
                              color: run.domain === 'electricity' ? THEME.semantic.info : THEME.accent.primaryLight,
                              border: `1px solid ${THEME.bg.border}`,
                              textTransform: 'capitalize',
                            }}>
                              {run.domain}
                            </span>
                          </td>
                          <td style={{ ...STYLES.td, fontWeight: 500, textTransform: 'capitalize' }}>
                            {String(run.model || '').replace(/_/g, ' ')}
                          </td>
                          <td style={{ ...STYLES.td, fontSize: 12, color: THEME.text.secondary }}>
                            {run.forecast_type === 'future' ? 'Future' : 'Test'}
                          </td>
                          <td style={{ ...STYLES.td, fontFamily: THEME.font.mono, fontSize: 12, color: THEME.text.secondary, whiteSpace: 'nowrap' }}>
                            {run.horizon != null ? `h=${run.horizon}` : '—'}
                          </td>
                          <td style={{ ...STYLES.td, fontFamily: THEME.font.mono, fontSize: 12 }}>
                            {run.metrics?.rmse != null ? formatNumber(run.metrics.rmse) : '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            {/* Domain & Latest Status Card */}
            <div style={{ background: THEME.bg.surface, border: `1px solid ${THEME.bg.border}`, borderRadius: THEME.radius.lg, padding: 20 }}>
              <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 14, color: THEME.text.primary }}>
                Domain Distribution
              </div>
              {Object.keys(domainDist).length === 0 ? (
                <div style={{ color: THEME.text.muted, fontSize: 13 }}>No domain activity recorded.</div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {Object.entries(domainDist).map(([domain, count]) => (
                    <div key={domain} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '8px 10px', background: THEME.bg.surfaceSubtle, borderRadius: THEME.radius.md, border: `1px solid ${domain === activeDomain ? THEME.accent.primaryBorder : THEME.bg.borderSubtle}`, fontSize: 13 }}>
                      <span style={{ textTransform: 'capitalize', color: domain === activeDomain ? THEME.accent.primaryLight : THEME.text.secondary, fontWeight: domain === activeDomain ? 600 : 500 }}>{domain}</span>
                      <span style={{ fontWeight: 700, color: THEME.text.primary, fontFamily: THEME.font.mono }}>{Number(count).toLocaleString()} runs</span>
                    </div>
                  ))}
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: THEME.text.muted, padding: '2px 4px 0' }}>
                    <span>Overall Total Runs</span>
                    <span style={{ fontFamily: THEME.font.mono, color: THEME.text.secondary }}>{Number(overallTotal).toLocaleString()}</span>
                  </div>
                </div>
              )}

              {latest && (
                <div style={{ marginTop: 20, paddingTop: 16, borderTop: `1px solid ${THEME.bg.borderSubtle}` }}>
                  <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 10, color: THEME.text.primary }}>
                    Latest Execution Metadata
                  </div>
                  <div style={{ fontSize: 12, color: THEME.text.secondary, display: 'flex', flexDirection: 'column', gap: 6 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: THEME.text.muted }}>Forecast Type:</span>
                      <strong style={{ color: THEME.text.primary, textTransform: 'capitalize' }}>{latest.forecast_type}</strong>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: THEME.text.muted }}>Artifact Source:</span>
                      <strong style={{ color: THEME.text.primary }}>{latest.artifact_source || '—'}</strong>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: THEME.text.muted }}>Predictions:</span>
                      <strong style={{ color: THEME.text.primary, fontFamily: THEME.font.mono }}>{latest.prediction_count ?? '—'} points</strong>
                    </div>
                  </div>
                </div>
              )}

              {typeof onNavigate === 'function' && (
                <button
                  type="button"
                  onClick={() => onNavigate('forecasting')}
                  style={{
                    marginTop: 20,
                    width: '100%',
                    ...STYLES.btnPrimary,
                    justifyContent: 'center',
                    padding: '10px 16px',
                  }}
                >
                  <span>Open Forecasting</span>
                  <ArrowRight size={15} />
                </button>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}

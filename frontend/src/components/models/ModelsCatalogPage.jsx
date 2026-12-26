// SmartXSense: AI Models Catalog Page
// Refactored with minimalist SaaS styling, Lucide icons, and unified design tokens.

import React, { useEffect, useState } from 'react';
import { Cpu, RefreshCw, CheckCircle2, XCircle, AlertCircle, Layers } from 'lucide-react';
import { fetchModelsCatalog } from '../../services/mlApi';
import { THEME, STYLES } from '../../styles/theme';

const Flag = ({ ok, labelYes = 'Supported', labelNo = 'Unsupported' }) => (
  <span style={{
    display: 'inline-flex',
    alignItems: 'center',
    gap: 4,
    color: ok ? THEME.semantic.success : THEME.text.muted,
    fontWeight: 500,
    fontSize: '12px',
  }}>
    {ok ? <CheckCircle2 size={13} style={{ color: THEME.semantic.success }} /> : <XCircle size={13} style={{ color: THEME.text.muted }} />}
    <span>{ok ? labelYes : labelNo}</span>
  </span>
);

export default function ModelsCatalogPage() {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [data, setData] = useState(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await fetchModelsCatalog());
    } catch (err) {
      setError(err.message || 'Unable to load model catalog.');
      setData(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  return (
    <div style={{ fontFamily: THEME.font.sans }}>
      {/* Page Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 24, flexWrap: 'wrap' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <h1 style={{ margin: 0, fontSize: 22, fontWeight: 700, color: THEME.text.primary, letterSpacing: '-0.02em' }}>
              Model Architecture Registry
            </h1>
            <span style={STYLES.badge('info')}>8 Algorithms</span>
          </div>
          <p style={{ margin: '4px 0 0', fontSize: 13, color: THEME.text.secondary }}>
            Live capabilities of statistical, tree-based, and deep sequence forecasting engines.
          </p>
        </div>
        <button type="button" onClick={load} disabled={loading} style={STYLES.btnSecondary}>
          <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
          <span>{loading ? 'Refreshing...' : 'Refresh'}</span>
        </button>
      </div>

      {error && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, background: THEME.semantic.dangerBg, border: `1px solid ${THEME.semantic.dangerBorder}`, borderRadius: THEME.radius.md, padding: 14, color: THEME.semantic.danger, marginBottom: 20 }}>
          <AlertCircle size={18} style={{ flexShrink: 0 }} />
          <span style={{ fontSize: 13 }}>{error}</span>
        </div>
      )}

      {loading && !data && (
        <div style={{ color: THEME.text.secondary, padding: '32px 0', fontSize: 13 }}>Loading architecture catalog...</div>
      )}

      {data && (
        <>
          <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', marginBottom: 20, fontSize: 12, color: THEME.text.secondary, background: THEME.bg.surfaceSubtle, padding: '10px 16px', borderRadius: THEME.radius.md, border: `1px solid ${THEME.bg.borderSubtle}` }}>
            <span>Available Domains: <strong style={{ color: THEME.text.primary }}>{(data.domains || []).join(', ')}</strong></span>
            <span>Attribution Supported: <strong style={{ color: THEME.text.primary }}>{(data.explainable_models || []).join(', ')}</strong></span>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 16 }}>
            {(data.models || []).map((model) => (
              <div
                key={model.key}
                style={{
                  background: THEME.bg.surface,
                  border: `1px solid ${THEME.bg.border}`,
                  borderRadius: THEME.radius.lg,
                  padding: 18,
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'space-between',
                }}
              >
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 4 }}>
                    <div style={{ fontSize: 15, fontWeight: 700, color: THEME.text.primary }}>{model.name}</div>
                    <span style={{ fontSize: 11, color: THEME.text.muted, background: THEME.bg.surfaceSubtle, padding: '2px 6px', borderRadius: 4, textTransform: 'uppercase', fontWeight: 600 }}>
                      {model.model_type?.replace(/_/g, ' ')}
                    </span>
                  </div>

                  <div style={{ marginTop: 14, display: 'flex', flexDirection: 'column', gap: 8 }}>
                    {[
                      { label: 'Domains', value: (model.domains || []).join(', ') || '—' },
                      { label: 'Artifact Cache', value: <Flag ok={model.persistence_supported} /> },
                      { label: 'SHAP / LIME', value: <Flag ok={model.explainability_supported} /> },
                      {
                        label: 'Future Horizon',
                        value: model.future_forecast_supported
                          ? `Supported (${(model.future_forecast_domains || []).join(', ')})`
                          : <Flag ok={false} />,
                      },
                    ].map((row) => (
                      <div key={row.label} style={{ display: 'flex', justifyContent: 'space-between', gap: 8, padding: '5px 0', borderBottom: `1px solid ${THEME.bg.borderSubtle}`, fontSize: 12 }}>
                        <span style={{ color: THEME.text.muted }}>{row.label}</span>
                        <span style={{ color: THEME.text.primary, textAlign: 'right', fontWeight: 500 }}>{row.value}</span>
                      </div>
                    ))}
                  </div>
                </div>

                {model.notes && (
                  <div style={{ marginTop: 12, padding: '8px 10px', background: THEME.semantic.warningBg, border: `1px solid ${THEME.semantic.warningBorder}`, borderRadius: THEME.radius.sm, fontSize: 11, color: THEME.semantic.warning, lineHeight: 1.45 }}>
                    {model.notes}
                  </div>
                )}
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}

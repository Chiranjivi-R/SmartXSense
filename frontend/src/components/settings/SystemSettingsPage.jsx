// SmartXSense: System Settings Page
// Refactored with minimalist SaaS styling, Lucide icons, and unified design tokens.

import React, { useEffect, useState } from 'react';
import { Settings, RefreshCw, CheckCircle2, XCircle, AlertCircle, Server } from 'lucide-react';
import { fetchSystemSettings } from '../../services/mlApi';
import { THEME, STYLES } from '../../styles/theme';

export default function SystemSettingsPage() {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [data, setData] = useState(null);
  const [lastUpdated, setLastUpdated] = useState(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await fetchSystemSettings();
      setData(response);
      setLastUpdated(new Date());
    } catch (err) {
      setError(err.message || 'Unable to load system information.');
      setData(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  return (
    <div style={{ maxWidth: 760, fontFamily: THEME.font.sans }}>
      {/* Page Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 24, flexWrap: 'wrap' }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 22, fontWeight: 700, color: THEME.text.primary, letterSpacing: '-0.02em' }}>
            System Settings &amp; Telemetry
          </h1>
          <p style={{ margin: '4px 0 0', fontSize: 13, color: THEME.text.secondary }}>
            Read-only platform specifications, active API interfaces, and deployment flags.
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
        <div style={{ color: THEME.text.secondary, padding: '32px 0', fontSize: 13 }}>Loading system parameters...</div>
      )}

      {data && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={STYLES.card}>
            <div style={{ fontWeight: 600, fontSize: 14, color: THEME.text.primary, marginBottom: 12 }}>
              Runtime Specifications
            </div>
            {[
              ['Application', data.application],
              ['Frontend Version', data.frontend_version],
              ['API Version', data.api_version],
              ['Backend Service', data.backend_status],
            ].map(([label, value]) => (
              <Row key={label} label={label} value={value} />
            ))}
          </div>

          <div style={STYLES.card}>
            <div style={{ fontWeight: 600, fontSize: 14, color: THEME.text.primary, marginBottom: 12 }}>
              Supported Domains &amp; Algorithms
            </div>
            <Row label="Domains" value={(data.supported_domains || []).join(', ')} />
            <Row label="Model Families" value={(data.supported_models || []).join(', ')} />
          </div>

          <div style={STYLES.card}>
            <div style={{ fontWeight: 600, fontSize: 14, color: THEME.text.primary, marginBottom: 12 }}>
              API Endpoints Status
            </div>
            {Object.entries(data.apis || {}).map(([key, value]) => (
              <Row key={key} label={key.replace(/_/g, ' ')} value={value ? 'Operational' : 'Offline'} ok={Boolean(value)} />
            ))}
          </div>

          <div style={STYLES.card}>
            <div style={{ fontWeight: 600, fontSize: 14, color: THEME.text.primary, marginBottom: 12 }}>
              Engine Feature Flags
            </div>
            {Object.entries(data.capabilities || {}).map(([key, value]) => (
              <Row key={key} label={key.replace(/_/g, ' ')} value={value ? 'Active' : 'Disabled'} ok={Boolean(value)} />
            ))}
            {(data.notes || []).map((note) => (
              <div key={note} style={{ marginTop: 12, fontSize: 12, color: THEME.text.muted, lineHeight: 1.5 }}>
                • {note}
              </div>
            ))}
          </div>

          <div style={STYLES.card}>
            <div style={{ fontWeight: 600, fontSize: 14, color: THEME.text.primary, marginBottom: 12 }}>
              Version Information
            </div>
            {[
              ['Application Version', data.application_version || 'N/A'],
              ['Frontend Version', data.frontend_version || 'N/A'],
              ['Backend Version', data.backend_version || 'N/A'],
              ['API Version', data.api_version || 'N/A'],
            ].map(([label, value]) => (
              <Row key={label} label={label} value={value} />
            ))}
          </div>

          <div style={STYLES.card}>
            <div style={{ fontWeight: 600, fontSize: 14, color: THEME.text.primary, marginBottom: 12 }}>
              Last Updated
            </div>
            <Row
              label="Last Telemetry Refresh"
              value={lastUpdated ? lastUpdated.toLocaleString() : 'N/A'}
            />
          </div>
        </div>
      )}
    </div>
  );
}

function Row({ label, value, ok }) {
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, padding: '10px 0', borderBottom: `1px solid ${THEME.bg.borderSubtle}`, fontSize: 13 }}>
      <span style={{ color: THEME.text.secondary }}>{label}</span>
      <span style={{
        color: ok === false ? THEME.semantic.danger : ok ? THEME.semantic.success : THEME.text.primary,
        fontWeight: ok !== undefined ? 600 : 500,
        textAlign: 'right',
        fontFamily: typeof value === 'number' ? THEME.font.mono : 'inherit',
      }}>
        {String(value)}
      </span>
    </div>
  );
}

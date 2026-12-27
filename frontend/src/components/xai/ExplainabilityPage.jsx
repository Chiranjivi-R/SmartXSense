// SmartXSense: Standalone Explainability (XAI) Workspace
// Reuses existing dataset registry, model options, and shared XaiPanel.

import React, { useEffect, useState } from 'react';
import {
  DOMAIN_FEATURE_ARTIFACTS,
  fetchDatasets,
  profileDataset,
} from '../../services/mlApi';
import { THEME, STYLES } from '../../styles/theme';
import XaiPanel from './XaiPanel';

const DEMO_FALLBACK_DATASETS = {
  retail: [
    {
      dataset_id: 'demo_retail',
      filename: 'Retail Sales Demo',
      domain: 'retail',
      features_dir: DOMAIN_FEATURE_ARTIFACTS.retail,
      file_available: true,
    },
  ],
  electricity: [
    {
      dataset_id: 'demo_electricity',
      filename: 'Electricity Load Demo',
      domain: 'electricity',
      features_dir: DOMAIN_FEATURE_ARTIFACTS.electricity,
      file_available: true,
    },
  ],
};

export default function ExplainabilityPage() {
  const [domain, setDomain] = useState('retail');
  const [datasets, setDatasets] = useState(DEMO_FALLBACK_DATASETS.retail);
  const [datasetId, setDatasetId] = useState('demo_retail');
  const [model, setModel] = useState('random_forest');
  const [semanticMappings, setSemanticMappings] = useState(null);
  const [target, setTarget] = useState(null);

  // Load available datasets for selected domain (gracefully falls back to demo datasets)
  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const res = await fetchDatasets({ domain });
        const rawList = Array.isArray(res?.datasets) ? res.datasets : [];
        const available = rawList.filter((d) => d.file_available !== false);
        const finalList = available.length > 0 ? available : DEMO_FALLBACK_DATASETS[domain];
        if (!cancelled) {
          setDatasets(finalList);
          setDatasetId(finalList[0]?.dataset_id || `demo_${domain}`);
        }
      } catch {
        if (!cancelled) {
          const fallback = DEMO_FALLBACK_DATASETS[domain];
          setDatasets(fallback);
          setDatasetId(fallback[0].dataset_id);
        }
      }
    };
    load();
    return () => { cancelled = true; };
  }, [domain]);

  // Fetch Phase B/C semantic mappings for Feature Groups classification
  useEffect(() => {
    let cancelled = false;
    if (!datasetId) return undefined;
    const loadProfile = async () => {
      try {
        const prof = await profileDataset({ datasetId, domain });
        if (!cancelled) {
          setSemanticMappings(prof?.semantic_mappings || null);
          setTarget(prof?.detected_target_column || prof?.target || (domain === 'electricity' ? 'demand_mw' : 'sales'));
        }
      } catch {
        if (!cancelled) {
          setSemanticMappings(null);
          setTarget(domain === 'electricity' ? 'demand_mw' : 'sales');
        }
      }
    };
    loadProfile();
    return () => { cancelled = true; };
  }, [datasetId, domain]);

  const activeDs = datasets.find((d) => d.dataset_id === datasetId) || datasets[0];
  const isDemo = !activeDs || activeDs.dataset_id.startsWith('demo_');
  const activeFeaturesDir = activeDs?.features_dir || (isDemo ? DOMAIN_FEATURE_ARTIFACTS[domain] : undefined);

  return (
    <div style={{ fontFamily: THEME.font.sans }}>
      {/* Page Header */}
      <div style={{ marginBottom: 24 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <h1 style={{ margin: 0, fontSize: 22, fontWeight: 700, color: THEME.text.primary, letterSpacing: '-0.02em' }}>
            Model Explainability &amp; Attribution
          </h1>
          <span style={STYLES.badge('info')}>XAI Workspace</span>
        </div>
        <p style={{ margin: '4px 0 0', fontSize: 13, color: THEME.text.secondary }}>
          Inspect global SHAP importance, local SHAP waterfalls, LIME surrogate approximations, side-by-side comparisons, and grounded AI explanations.
        </p>
      </div>

      {/* Control Configuration Card */}
      <div style={{ ...STYLES.card, marginBottom: 20 }}>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 14 }}>
          <div>
            <label style={{ display: 'block', fontSize: 11, fontWeight: 600, color: THEME.text.muted, marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Domain
            </label>
            <select
              value={domain}
              onChange={(e) => {
                const nextDomain = e.target.value;
                setDomain(nextDomain);
                setSemanticMappings(null);
              }}
              style={{ width: '100%', ...STYLES.select }}
            >
              <option value="retail">Retail Demand</option>
              <option value="electricity">Electricity Grid</option>
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: 11, fontWeight: 600, color: THEME.text.muted, marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Dataset
            </label>
            <select
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              style={{ width: '100%', ...STYLES.select }}
            >
              {datasets.map((d) => (
                <option key={d.dataset_id} value={d.dataset_id}>
                  {d.filename || d.dataset_name || d.dataset_id}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: 11, fontWeight: 600, color: THEME.text.muted, marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Model
            </label>
            <select
              value={model}
              onChange={(e) => setModel(e.target.value)}
              style={{ width: '100%', ...STYLES.select }}
            >
              <option value="random_forest">Random Forest</option>
              <option value="xgboost">XGBoost</option>
              {domain === 'electricity' && <option value="trend_xgboost">Trend XGBoost</option>}
              <option value="hybrid">Hybrid (Ensemble)</option>
              <option value="lstm">LSTM (Neural)</option>
              <option value="cnn_lstm">CNN-LSTM (Neural)</option>
            </select>
          </div>
        </div>
      </div>

      {/* Shared Explainability Panel */}
      <XaiPanel
        domain={domain}
        model={model}
        datasetId={activeDs?.dataset_id || `demo_${domain}`}
        datasetName={activeDs?.filename || activeDs?.dataset_name || `demo_${domain}`}
        datasetHash={activeDs?.content_hash}
        target={target || (domain === 'electricity' ? 'demand_mw' : 'sales')}
        featuresDir={activeFeaturesDir}
        semanticMappings={semanticMappings}
        autoLoad={domain !== 'electricity'}
        onDemandHint={domain === 'electricity'
          ? 'Electricity explainability runs on demand to keep navigation fast. Click Compute SHAP Global or choose another attribution method above.'
          : undefined}
        title="Attribution & AI Explanation"
      />
    </div>
  );
}

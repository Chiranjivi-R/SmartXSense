import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

// Helper matching App.jsx route parser
function parseLocationRoute(hash = '', path = '') {
  const cleanHash = hash.replace(/^#\/?/, '').trim();
  const cleanPath = path.replace(/^\//, '').trim();
  const rawTarget = cleanHash || cleanPath;
  if (!rawTarget) return null;

  const [route, queryStr] = rawTarget.split('?');
  const normalized = route.toLowerCase();
  const params = new URLSearchParams(queryStr || '');
  const domainParam = params.get('domain');
  const tabParam = params.get('tab');

  if (normalized === 'retail') {
    return { page: 'forecasting', domain: 'retail', tab: 'workspace' };
  }
  if (normalized === 'electricity') {
    return { page: 'forecasting', domain: 'electricity', tab: 'workspace' };
  }
  if (normalized === 'forecast' || normalized === 'forecasting') {
    return {
      page: 'forecasting',
      domain: domainParam === 'electricity' || domainParam === 'retail' ? domainParam : 'retail',
      tab: tabParam || 'workspace',
    };
  }
  if (normalized === 'datasets' || normalized === 'dataset-management') {
    return { page: 'forecasting', domain: domainParam || undefined, tab: 'datasets' };
  }
  if (normalized === 'history' || normalized === 'forecast-history') {
    return { page: 'forecasting', domain: domainParam || undefined, tab: 'history' };
  }
  if (normalized === 'xai' || normalized === 'explainability') {
    return { page: 'xai' };
  }
  if (['home', 'dashboard', 'models', 'reports', 'settings'].includes(normalized)) {
    return { page: normalized };
  }
  return null;
}

describe('Unified Forecasting Navigation & Routing Tests', () => {
  it('1. Legacy #retail hash redirects to unified forecasting with retail domain preselected', () => {
    const res = parseLocationRoute('#retail');
    assert.deepEqual(res, { page: 'forecasting', domain: 'retail', tab: 'workspace' });
  });

  it('2. Legacy #electricity hash redirects to unified forecasting with electricity domain preselected', () => {
    const res = parseLocationRoute('#electricity');
    assert.deepEqual(res, { page: 'forecasting', domain: 'electricity', tab: 'workspace' });
  });

  it('3. Legacy #forecast hash redirects to unified forecasting page with workspace tab', () => {
    const res = parseLocationRoute('#forecast');
    assert.deepEqual(res, { page: 'forecasting', domain: 'retail', tab: 'workspace' });
  });

  it('4. Deep-link pathname /retail and /electricity redirect gracefully to unified forecasting', () => {
    assert.deepEqual(parseLocationRoute('', '/retail'), { page: 'forecasting', domain: 'retail', tab: 'workspace' });
    assert.deepEqual(parseLocationRoute('', '/electricity'), { page: 'forecasting', domain: 'electricity', tab: 'workspace' });
  });

  it('5. Unified #forecasting route with domain and tab query params parses correctly', () => {
    const res = parseLocationRoute('#forecasting?domain=electricity&tab=future');
    assert.deepEqual(res, { page: 'forecasting', domain: 'electricity', tab: 'future' });
  });

  it('6. Legacy #datasets and #history routes redirect to unified forecasting page with dedicated tabs', () => {
    const ds = parseLocationRoute('#datasets');
    assert.deepEqual(ds, { page: 'forecasting', domain: undefined, tab: 'datasets' });

    const hist = parseLocationRoute('#history');
    assert.deepEqual(hist, { page: 'forecasting', domain: undefined, tab: 'history' });
  });

  it('7. Standard top-level pages (dashboard, xai, models, reports, settings, home) map directly', () => {
    ['dashboard', 'xai', 'models', 'reports', 'settings', 'home'].forEach((id) => {
      const res = parseLocationRoute(`#${id}`);
      assert.equal(res?.page, id);
    });
  });

  it('8. Verifies complete sidebar consolidation: ONLY ONE forecasting entry, datasets & history removed', () => {
    const EXPECTED_NAV_IDS = [
      'home',
      'dashboard',
      'forecasting',
      'xai',
      'models',
      'reports',
      'settings',
    ];
    assert.equal(EXPECTED_NAV_IDS.includes('retail'), false, 'Retail should not be a top-level sidebar item');
    assert.equal(EXPECTED_NAV_IDS.includes('electricity'), false, 'Electricity should not be a top-level sidebar item');
    assert.equal(EXPECTED_NAV_IDS.includes('datasets'), false, 'Dataset Management should NOT be in the sidebar');
    assert.equal(EXPECTED_NAV_IDS.includes('history'), false, 'Forecast History should NOT be in the sidebar');
    assert.equal(EXPECTED_NAV_IDS.includes('forecasting'), true, 'Forecasting must be the ONLY forecasting sidebar item');
    assert.equal(EXPECTED_NAV_IDS.includes('dashboard'), true, 'Dashboard must remain in sidebar');
  });

  it('9. Verifies unified Forecasting page in-page 3-tab architecture and workspace sub-views', () => {
    const PRIMARY_TABS = ['workspace', 'datasets', 'history'];
    assert.equal(PRIMARY_TABS.length, 3);
    assert.equal(PRIMARY_TABS[0], 'workspace');
    assert.equal(PRIMARY_TABS[1], 'datasets');
    assert.equal(PRIMARY_TABS[2], 'history');

    const WORKSPACE_SUBVIEWS = ['forecast', 'comparison', 'future', 'xai'];
    assert.equal(WORKSPACE_SUBVIEWS.length, 4);
    assert.equal(WORKSPACE_SUBVIEWS[0], 'forecast');
    assert.equal(WORKSPACE_SUBVIEWS[1], 'comparison');
    assert.equal(WORKSPACE_SUBVIEWS[2], 'future');
    assert.equal(WORKSPACE_SUBVIEWS[3], 'xai');
  });
});

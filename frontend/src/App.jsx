// SmartXSense: Explainable Hybrid Demand Forecasting Dashboard
// Refactored SaaS Interface following Linear, Stripe, and Vercel minimalist standards.

import { useState, useEffect } from "react";
import {
  Home,
  LayoutDashboard,
  TrendingUp,
  Sparkles,
  Cpu,
  FileText,
  Settings,
  Bell,
  LogOut,
  ChevronLeft,
  ChevronRight,
  Activity,
  ArrowRight,
  CheckCircle2,
  AlertCircle,
  Info,
  Brain,
  CloudSun,
  BarChart2,
  ShieldCheck,
  X,
} from "lucide-react";
import ForecastDashboard from "./components/forecasting/ForecastDashboard";
import OverviewDashboard from "./components/overview/OverviewDashboard";
import ExplainabilityPage from "./components/xai/ExplainabilityPage";
import ModelsCatalogPage from "./components/models/ModelsCatalogPage";
import ReportsPage from "./components/reports/ReportsPage";
import SystemSettingsPage from "./components/settings/SystemSettingsPage";
import { fetchAuthenticatedUser, login, refreshAccessToken } from "./services/mlApi";
import { THEME, STYLES, COLORS } from "./styles/theme";

const notifications = [
  { id: 1, type: "info", msg: "Demo path: Retail → Random Forest → Forecast runs full test evaluation.", time: "Guide" },
  { id: 2, type: "info", msg: "Auto Select objectively evaluates candidates on test validation RMSE.", time: "Guide" },
  { id: 3, type: "info", msg: "Future horizons generate outbound projections with uncertainty bounds.", time: "Guide" },
  { id: 4, type: "info", msg: "History and exports download pure data without saving local file paths.", time: "Guide" },
];

// ─── Sidebar Navigation ────────────────────────────────────────────────────────
const NAV_ITEMS = [
  { id: "home", icon: Home, label: "Home" },
  { id: "dashboard", icon: LayoutDashboard, label: "Dashboard" },
  { id: "forecasting", icon: TrendingUp, label: "Forecasting" },
  { id: "xai", icon: Sparkles, label: "Explainability" },
  { id: "models", icon: Cpu, label: "AI Models" },
  { id: "reports", icon: FileText, label: "Reports" },
  { id: "settings", icon: Settings, label: "Settings" },
];

const Sidebar = ({ active, setActive, collapsed, setCollapsed }) => (
  <div style={{
    width: collapsed ? 64 : 220,
    minHeight: "100vh",
    background: THEME.bg.surfaceSubtle,
    borderRight: `1px solid ${THEME.bg.border}`,
    display: "flex",
    flexDirection: "column",
    transition: THEME.transition,
    position: "fixed",
    top: 0,
    left: 0,
    zIndex: 100,
    overflow: "hidden",
    fontFamily: THEME.font.sans,
  }}>
    <div style={{
      height: 56,
      padding: collapsed ? "0 18px" : "0 18px",
      borderBottom: `1px solid ${THEME.bg.border}`,
      display: "flex",
      alignItems: "center",
      gap: 10,
    }}>
      <div style={{
        width: 30,
        height: 30,
        borderRadius: THEME.radius.md,
        background: THEME.accent.primarySubtle,
        border: `1px solid ${THEME.accent.primaryBorder}`,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        color: THEME.accent.primaryLight,
        flexShrink: 0,
      }}>
        <Activity size={17} strokeWidth={2.2} />
      </div>
      {!collapsed && (
        <div style={{ display: "flex", alignItems: "baseline", gap: 6 }}>
          <span style={{ fontWeight: 700, fontSize: 14, color: THEME.text.primary, letterSpacing: "-0.01em" }}>
            SmartXSense
          </span>
          <span style={{ fontSize: 10, fontWeight: 600, color: THEME.text.muted, background: THEME.bg.surface, border: `1px solid ${THEME.bg.border}`, padding: '1px 5px', borderRadius: 4 }}>
            v2.4
          </span>
        </div>
      )}
    </div>

    <nav style={{ flex: 1, padding: "12px 8px" }}>
      {NAV_ITEMS.map(item => {
        const Icon = item.icon;
        const isActive = active === item.id;
        return (
          <button
            key={item.id}
            onClick={() => setActive(item.id)}
            title={collapsed ? item.label : undefined}
            style={{
              width: "100%",
              display: "flex",
              alignItems: "center",
              gap: 12,
              padding: collapsed ? "9px 14px" : "9px 12px",
              borderRadius: THEME.radius.md,
              border: `1px solid ${isActive ? THEME.accent.primaryBorder : 'transparent'}`,
              cursor: "pointer",
              marginBottom: 3,
              background: isActive ? THEME.accent.primarySubtle : "transparent",
              color: isActive ? THEME.accent.primaryLight : THEME.text.secondary,
              fontWeight: isActive ? 600 : 400,
              fontSize: 13,
              transition: THEME.transition,
              textAlign: "left",
              whiteSpace: "nowrap",
            }}
          >
            <Icon size={17} strokeWidth={isActive ? 2.2 : 1.8} style={{ flexShrink: 0 }} />
            {!collapsed && <span>{item.label}</span>}
          </button>
        );
      })}
    </nav>

    <div style={{ padding: 8, borderTop: `1px solid ${THEME.bg.border}` }}>
      <button
        onClick={() => setCollapsed(!collapsed)}
        style={{
          width: "100%",
          display: "flex",
          alignItems: "center",
          justifyContent: collapsed ? "center" : "space-between",
          padding: "7px 10px",
          borderRadius: THEME.radius.md,
          background: "transparent",
          border: `1px solid ${THEME.bg.border}`,
          color: THEME.text.secondary,
          cursor: "pointer",
          fontSize: 12,
          fontWeight: 500,
          transition: THEME.transition,
        }}
      >
        {!collapsed && <span>Collapse</span>}
        {collapsed ? <ChevronRight size={15} /> : <ChevronLeft size={15} />}
      </button>
    </div>
  </div>
);

// ─── Top Bar ──────────────────────────────────────────────────────────────────
const TopBar = ({ page, showNotifs, setShowNotifs, user, forecastingDomain, setForecastingDomain }) => {
  const activeDomain = forecastingDomain === "electricity" ? "electricity" : "retail";
  return (
    <div style={{
      height: 56,
      background: THEME.bg.surface,
      borderBottom: `1px solid ${THEME.bg.border}`,
      display: "flex",
      alignItems: "center",
      padding: "0 20px",
      gap: 14,
      fontFamily: THEME.font.sans,
    }}>
      <div style={{ flex: 1, display: "flex", alignItems: "center", gap: 10, minWidth: 0, overflowX: "auto" }}>
        <span style={{
          fontSize: 11,
          fontWeight: 600,
          color: THEME.text.muted,
          textTransform: "uppercase",
          letterSpacing: "0.04em",
          whiteSpace: "nowrap",
        }}>
          Active Domain
        </span>
        <div
          role="group"
          aria-label="Active Forecasting Domain"
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 3,
            background: THEME.bg.surfaceSubtle,
            padding: 3,
            borderRadius: THEME.radius.md,
            border: `1px solid ${THEME.bg.borderSubtle}`,
            flexShrink: 0,
          }}
        >
          {[
            { id: "retail", label: "Retail Demand" },
            { id: "electricity", label: "Electricity Load" },
          ].map((opt) => {
            const isSelected = activeDomain === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => {
                  if (opt.id !== activeDomain && typeof setForecastingDomain === "function") {
                    setForecastingDomain(opt.id);
                  }
                }}
                style={{
                  background: isSelected ? THEME.accent.primarySubtle : "transparent",
                  border: `1px solid ${isSelected ? THEME.accent.primaryBorder : "transparent"}`,
                  color: isSelected ? THEME.accent.primaryLight : THEME.text.secondary,
                  borderRadius: THEME.radius.sm,
                  padding: "4px 10px",
                  fontSize: 12,
                  fontWeight: isSelected ? 600 : 500,
                  cursor: "pointer",
                  whiteSpace: "nowrap",
                  transition: THEME.transition,
                  fontFamily: THEME.font.sans,
                }}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <span style={{
          display: "inline-flex",
          alignItems: "center",
          gap: 5,
          padding: "3px 8px",
          background: THEME.semantic.successBg,
          border: `1px solid ${THEME.semantic.successBorder}`,
          borderRadius: THEME.radius.sm,
          color: THEME.semantic.success,
          fontSize: 11,
          fontWeight: 600,
        }}>
          <span style={{ width: 6, height: 6, borderRadius: "50%", background: THEME.semantic.success }} />
          Local
        </span>
        <span style={{
          display: "inline-flex",
          alignItems: "center",
          padding: "3px 8px",
          background: THEME.bg.surfaceSubtle,
          border: `1px solid ${THEME.bg.border}`,
          borderRadius: THEME.radius.sm,
          color: THEME.text.secondary,
          fontSize: 11,
          fontWeight: 600,
          textTransform: "capitalize",
        }}>
          {user?.role || "analyst"}
        </span>
      </div>

      <button
        onClick={() => setShowNotifs(!showNotifs)}
        title="Notifications"
        style={{
          position: "relative",
          background: "transparent",
          border: `1px solid ${THEME.bg.border}`,
          borderRadius: THEME.radius.md,
          padding: "7px 10px",
          color: THEME.text.secondary,
          cursor: "pointer",
          display: "flex",
          alignItems: "center",
          transition: THEME.transition,
        }}
      >
        <Bell size={15} />
        <span style={{
          position: "absolute",
          top: 5,
          right: 5,
          width: 6,
          height: 6,
          borderRadius: "50%",
          background: THEME.accent.primaryLight,
        }} />
      </button>

      <div style={{
        width: 30,
        height: 30,
        borderRadius: "50%",
        background: THEME.accent.primarySubtle,
        border: `1px solid ${THEME.accent.primaryBorder}`,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        fontSize: 12,
        fontWeight: 700,
        color: THEME.accent.primaryLight,
        userSelect: "none",
      }}>
        {user?.email ? user.email.charAt(0).toUpperCase() : 'A'}
      </div>

      <button
        onClick={() => {
          window.localStorage.removeItem('smartxsense_access_token');
          window.localStorage.removeItem('smartxsense_refresh_token');
          window.dispatchEvent(new CustomEvent('smartxsense:session-expired'));
        }}
        title="Sign out"
        style={{
          background: "transparent",
          border: `1px solid ${THEME.bg.border}`,
          borderRadius: THEME.radius.md,
          padding: "6px 10px",
          color: THEME.text.secondary,
          cursor: "pointer",
          fontSize: 12,
          fontWeight: 500,
          display: "flex",
          alignItems: "center",
          gap: 6,
          transition: THEME.transition,
        }}
      >
        <LogOut size={13} />
        <span>Sign out</span>
      </button>
    </div>
  );
};

// ─── Sign In Screen ───────────────────────────────────────────────────────────
const LoginPage = ({ onLogin, error }) => {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const submit = async (event) => {
    event.preventDefault();
    setSubmitting(true);
    await onLogin(email, password);
    setSubmitting(false);
  };
  return (
    <div style={{ minHeight: '100vh', background: THEME.bg.canvas, display: 'grid', placeItems: 'center', padding: 24, fontFamily: THEME.font.sans }}>
      <form onSubmit={submit} style={{ width: '100%', maxWidth: 380, background: THEME.bg.surface, border: `1px solid ${THEME.bg.border}`, borderRadius: THEME.radius.xl, padding: 28, boxShadow: '0 12px 36px rgba(0,0,0,0.4)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 16 }}>
          <div style={{ width: 32, height: 32, borderRadius: THEME.radius.md, background: THEME.accent.primarySubtle, border: `1px solid ${THEME.accent.primaryBorder}`, display: 'flex', alignItems: 'center', justifyContent: 'center', color: THEME.accent.primaryLight }}>
            <Activity size={18} strokeWidth={2.2} />
          </div>
          <span style={{ fontSize: 16, fontWeight: 700, color: THEME.text.primary, letterSpacing: '-0.01em' }}>SmartXSense</span>
        </div>
        <h1 style={{ margin: '0 0 6px', fontSize: 20, fontWeight: 700, color: THEME.text.primary }}>Sign in to workspace</h1>
        <p style={{ margin: '0 0 20px', color: THEME.text.secondary, fontSize: 13, lineHeight: 1.5 }}>
          Enter your credentials to access your demand forecasting models and datasets.
        </p>

        {error && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '10px 12px', background: THEME.semantic.dangerBg, border: `1px solid ${THEME.semantic.dangerBorder}`, borderRadius: THEME.radius.md, color: THEME.semantic.danger, fontSize: 13, marginBottom: 16 }}>
            <AlertCircle size={16} style={{ flexShrink: 0 }} />
            <span>{error}</span>
          </div>
        )}

        <label style={{ display: 'block', color: THEME.text.secondary, fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
          Email
          <input
            required
            type="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            style={{ width: '100%', marginTop: 6, ...STYLES.input }}
            onFocus={e => e.target.style.borderColor = THEME.bg.borderFocus}
            onBlur={e => e.target.style.borderColor = THEME.bg.border}
          />
        </label>
        <label style={{ display: 'block', color: THEME.text.secondary, fontSize: 12, fontWeight: 600, marginTop: 14, marginBottom: 6 }}>
          Password
          <input
            required
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            style={{ width: '100%', marginTop: 6, ...STYLES.input }}
            onFocus={e => e.target.style.borderColor = THEME.bg.borderFocus}
            onBlur={e => e.target.style.borderColor = THEME.bg.border}
          />
        </label>

        <button
          disabled={submitting}
          type="submit"
          style={{ width: '100%', marginTop: 22, ...STYLES.btnPrimary, justifyContent: 'center', padding: '10px 16px' }}
        >
          {submitting ? 'Authenticating...' : 'Sign in'}
        </button>
      </form>
    </div>
  );
};

// ─── Notification Panel ───────────────────────────────────────────────────────
const NotifPanel = ({ onClose }) => (
  <div style={{
    position: "fixed",
    top: 64,
    right: 20,
    width: 360,
    background: THEME.bg.surface,
    border: `1px solid ${THEME.bg.border}`,
    borderRadius: THEME.radius.lg,
    zIndex: 200,
    boxShadow: "0 16px 40px rgba(0, 0, 0, 0.45)",
    overflow: "hidden",
    fontFamily: THEME.font.sans,
  }}>
    <div style={{ padding: "12px 16px", borderBottom: `1px solid ${THEME.bg.border}`, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
      <span style={{ fontWeight: 600, color: THEME.text.primary, fontSize: 13 }}>System Guidance</span>
      <button onClick={onClose} style={{ background: "transparent", border: "none", color: THEME.text.muted, cursor: "pointer", display: "flex" }}>
        <X size={16} />
      </button>
    </div>
    {notifications.map(n => (
      <div key={n.id} style={{ padding: "12px 16px", borderBottom: `1px solid ${THEME.bg.borderSubtle}`, display: "flex", gap: 10 }}>
        <Info size={16} style={{ color: THEME.accent.primaryLight, flexShrink: 0, marginTop: 2 }} />
        <div>
          <div style={{ fontSize: 12, color: THEME.text.primary, lineHeight: 1.45 }}>{n.msg}</div>
          <div style={{ fontSize: 11, color: THEME.text.muted, marginTop: 4 }}>{n.time}</div>
        </div>
      </div>
    ))}
  </div>
);

// ─── Landing Page ─────────────────────────────────────────────────────────────
const HomePage = ({ setActive }) => {
  const features = [
    { icon: Brain, title: "Hybrid AI Models", desc: "Tree ensembles, deep sequence models, and statistical baselines for demand forecasting." },
    { icon: Sparkles, title: "Explainable AI (XAI)", desc: "SHAP and LIME attribution that quantify why each prediction was generated." },
    { icon: TrendingUp, title: "End-to-End Workflow", desc: "Upload datasets, evaluate on held-out test splits, and project future horizons." },
    { icon: CloudSun, title: "Weather Integration", desc: "Exogenous covariates including temperature, rainfall, and humidity profiles." },
    { icon: BarChart2, title: "Model Comparison", desc: "Side-by-side benchmark tables, residual plots, and validation rankings." },
    { icon: ShieldCheck, title: "Confidence & Feature Agreement", desc: "Compare SHAP and LIME feature contributions to understand prediction influence and agreement." },
  ];

  return (
    <div style={{ fontFamily: THEME.font.sans, padding: "40px 32px", maxWidth: 1100, margin: "0 auto" }}>
      <div style={{ textAlign: "center", padding: "48px 0 56px", borderBottom: `1px solid ${THEME.bg.border}` }}>
        <div style={{ display: "inline-flex", alignItems: "center", gap: 6, padding: "3px 10px", background: THEME.accent.primarySubtle, border: `1px solid ${THEME.accent.primaryBorder}`, borderRadius: THEME.radius.full, color: THEME.accent.primaryLight, fontSize: 12, fontWeight: 600, marginBottom: 20 }}>
          <Activity size={13} />
          <span>Explainable Hybrid Demand Forecasting</span>
        </div>
        <h1 style={{ fontSize: 40, fontWeight: 800, color: THEME.text.primary, letterSpacing: "-0.03em", margin: "0 0 16px", lineHeight: 1.15 }}>
          Predict demand with precision.<br />Understand why it happens.
        </h1>
        <p style={{ fontSize: 16, color: THEME.text.secondary, maxWidth: 640, margin: "0 auto 32px", lineHeight: 1.6 }}>
          A unified time-series platform for Retail inventory and Electricity systems. Evaluates statistical baselines and deep neural models with transparent feature attribution.
        </p>
        <div style={{ display: "flex", gap: 12, justifyContent: "center", flexWrap: "wrap" }}>
          <button
            onClick={() => setActive("dashboard")}
            style={{ ...STYLES.btnPrimary, padding: "10px 22px", fontSize: 14 }}
          >
            <span>Open Dashboard</span>
            <ArrowRight size={15} />
          </button>
          <button
            onClick={() => setActive("forecasting")}
            style={{ ...STYLES.btnSecondary, padding: "10px 22px", fontSize: 14 }}
          >
            Forecasting Workspace
          </button>
        </div>
      </div>

      <div style={{ padding: "48px 0" }}>
        <div style={{ marginBottom: 28 }}>
          <h2 style={{ fontSize: 20, fontWeight: 700, color: THEME.text.primary, margin: "0 0 6px" }}>Platform Capabilities</h2>
          <p style={{ fontSize: 13, color: THEME.text.secondary, margin: 0 }}>Core architectures powering transparent demand intelligence.</p>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: 16 }}>
          {features.map((f, i) => {
            const Icon = f.icon;
            return (
              <div
                key={i}
                style={{
                  background: THEME.bg.surface,
                  border: `1px solid ${THEME.bg.border}`,
                  borderRadius: THEME.radius.lg,
                  padding: 20,
                  transition: THEME.transition,
                }}
              >
                <div style={{
                  width: 34,
                  height: 34,
                  borderRadius: THEME.radius.md,
                  background: THEME.accent.primarySubtle,
                  border: `1px solid ${THEME.accent.primaryBorder}`,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  color: THEME.accent.primaryLight,
                  marginBottom: 14,
                }}>
                  <Icon size={18} strokeWidth={2} />
                </div>
                <h3 style={{ fontSize: 15, fontWeight: 600, color: THEME.text.primary, margin: "0 0 6px" }}>{f.title}</h3>
                <p style={{ fontSize: 13, color: THEME.text.secondary, margin: 0, lineHeight: 1.55 }}>{f.desc}</p>
              </div>
            );
          })}
        </div>
      </div>

      <div style={{ padding: "32px 0 48px", borderTop: `1px solid ${THEME.bg.border}` }}>
        <div style={{ marginBottom: 24 }}>
          <h2 style={{ fontSize: 20, fontWeight: 700, color: THEME.text.primary, margin: "0 0 6px" }}>Why Explainable AI?</h2>
          <p style={{ fontSize: 13, color: THEME.text.secondary, margin: 0 }}>Black-box models create operational risk. SmartXSense provides transparent attribution.</p>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 16 }}>
          {[
            { title: "Regulatory Compliance", desc: "Audit trails meeting transparency requirements for enterprise decisioning.", color: THEME.accent.primaryLight },
            { title: "Stakeholder Trust", desc: "Operations and finance teams act confidently when drivers are visible.", color: THEME.semantic.success },
            { title: "Rapid Debugging", desc: "Quickly detect data drift, spurious correlation, or schema issues.", color: THEME.semantic.warning },
            { title: "Domain Alignment", desc: "Allows domain experts to sanity-check model reasoning against business logic.", color: THEME.semantic.info },
          ].map((b, i) => (
            <div key={i} style={{ background: THEME.bg.surface, border: `1px solid ${THEME.bg.border}`, borderLeft: `3px solid ${b.color}`, borderRadius: THEME.radius.md, padding: 16 }}>
              <h4 style={{ color: THEME.text.primary, fontSize: 14, fontWeight: 600, margin: "0 0 6px" }}>{b.title}</h4>
              <p style={{ color: THEME.text.secondary, fontSize: 12, margin: 0, lineHeight: 1.5 }}>{b.desc}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

export default function App() {
  const [active, setActive] = useState("home");
  const [forecastingDomain, setForecastingDomain] = useState("retail");
  const [forecastingTab, setForecastingTab] = useState("forecast");
  const [collapsed, setCollapsed] = useState(false);
  const [showNotifs, setShowNotifs] = useState(false);
  const [loading, setLoading] = useState(true);
  const [user, setUser] = useState(null);
  const [accessToken, setAccessToken] = useState(() => window.localStorage.getItem('smartxsense_access_token'));
  const [loginError, setLoginError] = useState(null);

  // Routing, hash synchronization and deep links
  useEffect(() => {
    const applyLocationRoute = () => {
      const hash = window.location.hash ? window.location.hash.replace(/^#\/?/, '').trim() : '';
      const path = window.location.pathname ? window.location.pathname.replace(/^\//, '').trim() : '';
      const target = hash || path;
      if (!target) return;

      const [route, queryStr] = target.split('?');
      const normalized = route.toLowerCase();
      const params = new URLSearchParams(queryStr || '');
      const domainParam = params.get('domain');
      const tabParam = params.get('tab');

      if (normalized === 'retail') {
        setActive('forecasting');
        setForecastingDomain('retail');
        setForecastingTab('workspace');
      } else if (normalized === 'electricity') {
        setActive('forecasting');
        setForecastingDomain('electricity');
        setForecastingTab('workspace');
      } else if (normalized === 'forecast' || normalized === 'forecasting') {
        setActive('forecasting');
        if (domainParam === 'electricity' || domainParam === 'retail') {
          setForecastingDomain(domainParam);
        }
        if (tabParam) setForecastingTab(tabParam);
      } else if (normalized === 'datasets' || normalized === 'dataset-management') {
        setActive('forecasting');
        setForecastingTab('datasets');
        if (domainParam === 'electricity' || domainParam === 'retail') {
          setForecastingDomain(domainParam);
        }
      } else if (normalized === 'history' || normalized === 'forecast-history') {
        setActive('forecasting');
        setForecastingTab('history');
        if (domainParam === 'electricity' || domainParam === 'retail') {
          setForecastingDomain(domainParam);
        }
      } else if (normalized === 'xai' || normalized === 'explainability') {
        setActive('xai');
      } else if (['home', 'dashboard', 'models', 'reports', 'settings'].includes(normalized)) {
        setActive(normalized);
      }
    };

    applyLocationRoute();
    window.addEventListener('hashchange', applyLocationRoute);
    return () => window.removeEventListener('hashchange', applyLocationRoute);
  }, []);

  const handleNavigate = (pageId, options = {}) => {
    let targetPage = pageId;
    let targetDomain = options.domain || forecastingDomain;
    let targetTab = options.tab;

    if (pageId === 'retail') {
      targetPage = 'forecasting';
      targetDomain = 'retail';
      targetTab = targetTab || 'workspace';
    } else if (pageId === 'electricity') {
      targetPage = 'forecasting';
      targetDomain = 'electricity';
      targetTab = targetTab || 'workspace';
    } else if (pageId === 'forecast') {
      targetPage = 'forecasting';
      targetTab = targetTab || 'workspace';
    } else if (pageId === 'datasets') {
      targetPage = 'forecasting';
      targetTab = 'datasets';
    } else if (pageId === 'history') {
      targetPage = 'forecasting';
      targetTab = 'history';
    } else if (pageId === 'forecasting') {
      targetTab = targetTab || forecastingTab || 'workspace';
    }

    if (targetDomain) setForecastingDomain(targetDomain);
    if (targetTab) setForecastingTab(targetTab);
    setActive(targetPage);

    const hashSuffix = targetTab && targetTab !== 'workspace' && targetTab !== 'forecast' ? `?tab=${targetTab}` : '';
    const desiredHash = `#${targetPage}${hashSuffix}`;
    if (window.location.hash !== desiredHash) {
      window.location.hash = desiredHash;
    }
  };

  const handleTabChange = (tab) => {
    setForecastingTab(tab);
    setActive('forecasting');
    const hashSuffix = tab && tab !== 'workspace' && tab !== 'forecast' ? `?tab=${tab}` : '';
    const desiredHash = `#forecasting${hashSuffix}`;
    if (window.location.hash !== desiredHash) {
      window.location.hash = desiredHash;
    }
  };

  useEffect(() => {
    // Loading animation
    const t = setTimeout(() => setLoading(false), 1200);
    return () => clearTimeout(t);
  }, []);

  useEffect(() => {
    const handleExpired = () => {
      window.localStorage.removeItem('smartxsense_access_token');
      window.localStorage.removeItem('smartxsense_refresh_token');
      setAccessToken(null);
      setUser(null);
      setLoginError('Your session has expired. Please sign in again.');
    };

    const handleRefreshed = (e) => {
      if (e.detail?.accessToken) {
        setAccessToken(e.detail.accessToken);
      }
    };

    window.addEventListener('smartxsense:session-expired', handleExpired);
    window.addEventListener('smartxsense:token-refreshed', handleRefreshed);
    return () => {
      window.removeEventListener('smartxsense:session-expired', handleExpired);
      window.removeEventListener('smartxsense:token-refreshed', handleRefreshed);
    };
  }, []);

  useEffect(() => {
    if (!accessToken) return;
    fetchAuthenticatedUser(accessToken)
      .then(setUser)
      .catch(async () => {
        const refreshed = await refreshAccessToken();
        if (refreshed) {
          setAccessToken(refreshed);
          try {
            const u = await fetchAuthenticatedUser(refreshed);
            setUser(u);
            return;
          } catch {
            // fall through to clear state
          }
        }
        window.localStorage.removeItem('smartxsense_access_token');
        window.localStorage.removeItem('smartxsense_refresh_token');
        setAccessToken(null);
        setUser(null);
      });
  }, [accessToken]);

  const handleLogin = async (email, password) => {
    setLoginError(null);
    try {
      const session = await login({ email, password });
      window.localStorage.setItem('smartxsense_access_token', session.access_token);
      if (session.refresh_token) {
        window.localStorage.setItem('smartxsense_refresh_token', session.refresh_token);
      }
      setAccessToken(session.access_token);
      setUser(session.user);
    } catch (error) {
      setLoginError(error.message || 'Unable to sign in.');
    }
  };

  // Loading screen
    if (loading) return (
    <div style={{
      minHeight: "100vh",
      background: THEME.bg.canvas,
      display: "flex",
      flexDirection: "column",
      alignItems: "center",
      justifyContent: "center",
      fontFamily: THEME.font.sans,
    }}>
      <div style={{
        width: 40,
        height: 40,
        borderRadius: THEME.radius.md,
        background: THEME.accent.primarySubtle,
        border: `1px solid ${THEME.accent.primaryBorder}`,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        color: THEME.accent.primaryLight,
        marginBottom: 14,
      }}>
        <Activity size={22} strokeWidth={2.2} />
      </div>
      <div style={{ fontSize: 16, fontWeight: 700, color: THEME.text.primary, letterSpacing: "-0.01em" }}>
        SmartXSense
      </div>
      <div style={{ fontSize: 12, color: THEME.text.muted, marginTop: 4 }}>Loading workspace...</div>
      <div style={{ marginTop: 20, width: 120, height: 2, background: THEME.bg.border, borderRadius: 2, overflow: "hidden" }}>
        <div style={{
          height: "100%",
          background: THEME.accent.primaryLight,
          animation: "load 1.2s ease-out forwards",
        }} />
      </div>
      <style>{`
        @keyframes load { from { width: 0%; } to { width: 100%; } }
      `}</style>
    </div>
  );

  if (!user) return <LoginPage onLogin={handleLogin} error={loginError} />;

  const sideW = collapsed ? 64 : 220;
  const isHome = active === "home";

  const pageComponents = {
    home: <HomePage setActive={handleNavigate} />,
    dashboard: (
      <OverviewDashboard
        onNavigate={handleNavigate}
        selectedDomain={forecastingDomain}
        onDomainChange={setForecastingDomain}
      />
    ),
    forecasting: (
      <ForecastDashboard
        initialDomain={forecastingDomain}
        initialTab={forecastingTab}
        onTabChange={handleTabChange}
        onDomainChange={setForecastingDomain}
        userRole={user?.role}
        accessToken={accessToken}
      />
    ),
    datasets: (
      <ForecastDashboard
        initialDomain={forecastingDomain}
        initialTab="datasets"
        onTabChange={handleTabChange}
        onDomainChange={setForecastingDomain}
        userRole={user?.role}
        accessToken={accessToken}
      />
    ),
    history: (
      <ForecastDashboard
        initialDomain={forecastingDomain}
        initialTab="history"
        onTabChange={handleTabChange}
        onDomainChange={setForecastingDomain}
        userRole={user?.role}
        accessToken={accessToken}
      />
    ),
    retail: (
      <ForecastDashboard
        initialDomain="retail"
        initialTab="forecast"
        onTabChange={handleTabChange}
        onDomainChange={setForecastingDomain}
        userRole={user?.role}
        accessToken={accessToken}
      />
    ),
    electricity: (
      <ForecastDashboard
        initialDomain="electricity"
        initialTab="forecast"
        onTabChange={handleTabChange}
        onDomainChange={setForecastingDomain}
        userRole={user?.role}
        accessToken={accessToken}
      />
    ),
    forecast: (
      <ForecastDashboard
        initialDomain={forecastingDomain}
        initialTab="forecast"
        onTabChange={handleTabChange}
        onDomainChange={setForecastingDomain}
        userRole={user?.role}
        accessToken={accessToken}
      />
    ),
    xai: <ExplainabilityPage />,
    models: <ModelsCatalogPage />,
    reports: <ReportsPage />,
    settings: <SystemSettingsPage />,
  };

  return (
    <div style={{ minHeight: "100vh", background: THEME.bg.canvas, fontFamily: "'Space Grotesk', sans-serif", color: THEME.text.primary }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700;900&family=Space+Mono:wght@400;700&display=swap');
        * { box-sizing: border-box; }
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: ${THEME.bg.canvas}; }
        ::-webkit-scrollbar-thumb { background: ${THEME.bg.borderSubtle}; border-radius: 3px; }
        input[type=range] { cursor: pointer; }
        select option { background: ${THEME.bg.surface}; }
      `}</style>

      {/* Sidebar */}
      <Sidebar active={active} setActive={handleNavigate} collapsed={collapsed} setCollapsed={setCollapsed} />

      {/* Main Content */}
      <div style={{ marginLeft: sideW, transition: "margin-left 0.3s ease", minHeight: "100vh" }}>
        {/* TopBar always visible except home hero */}
        <div style={{ position: "sticky", top: 0, zIndex: 50 }}>
          <TopBar
            page={active}
            showNotifs={showNotifs}
            setShowNotifs={setShowNotifs}
            user={user}
            forecastingDomain={forecastingDomain}
            setForecastingDomain={setForecastingDomain}
          />
        </div>

        {/* Notification Panel */}
        {showNotifs && <NotifPanel onClose={() => setShowNotifs(false)} />}

        {/* Page Content */}
        <div style={{ padding: isHome ? 0 : "32px 32px" }}>
          {pageComponents[active] || pageComponents.dashboard}
        </div>
      </div>
    </div>
  );
}

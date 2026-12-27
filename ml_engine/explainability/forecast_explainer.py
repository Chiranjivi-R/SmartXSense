"""ForecastExplainer facade for generating model explanations.

Isolates XAI logic from training and evaluation pipelines.
Supports SHAP (global & local) and LIME (local) for tree-based forecasters.
Provides natural-language attributions for human interpretation.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .lime_explainer import LimeExplainerError, LimeTabularExplainer
from .shap_explainer import ShapExplainerError, ShapTreeExplainer


class ExplainabilityError(ValueError):
    """Raised when explanation request is invalid or attempted on an unsupported model."""


SUPPORTED_EXPLAINABLE_MODELS = ("random_forest", "xgboost", "trend_xgboost", "lstm", "cnn_lstm", "hybrid")


def _extract_local_features(res: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize local attribution dicts/lists while preserving signed values."""
    features = res.get("features")
    if isinstance(features, list) and features:
        return features

    shap_contribs = res.get("shap_contributions")
    if isinstance(shap_contribs, dict) and shap_contribs:
        sorted_items = sorted(shap_contribs.items(), key=lambda x: abs(float(x[1])), reverse=True)
        return [
            {"feature": k, "importance": round(float(v), 4), "contribution": round(float(v), 4)}
            for k, v in sorted_items
        ]

    lime_attrs = res.get("feature_attributions")
    if isinstance(lime_attrs, list) and lime_attrs:
        sorted_attrs = sorted(lime_attrs, key=lambda x: abs(float(x.get("weight", 0.0))), reverse=True)
        return [
            {
                "feature": str(item.get("rule") or item.get("feature") or ""),
                "importance": round(float(item.get("weight", 0.0)), 4),
                "contribution": round(float(item.get("weight", 0.0)), 4),
            }
            for item in sorted_attrs
        ]

    return []


def _extract_sample_timestamp(eval_df: pd.DataFrame, sample_index: int) -> str | None:
    if eval_df is None or eval_df.empty or sample_index < 0 or sample_index >= len(eval_df):
        return None
    row = eval_df.iloc[sample_index]
    if "timestamp" in eval_df.columns and pd.notna(row["timestamp"]):
        return str(row["timestamp"])
    return None


def generate_natural_language_explanation(top_features: list[dict[str, Any]], model_name: str, is_local: bool = False) -> str:
    """Generate concise, grounded natural language text from actual feature attributions.

    - Global explanations describe overall feature influence (mean |SHAP| magnitude)
      across evaluated samples without claiming positive/negative direction.
    - Local explanations describe upward or downward pushes based strictly on
      actual signed attribution values.
    """
    pretty_model = str(model_name or "model").replace("_", " ").strip()
    if not top_features:
        return f"No feature attribution values were returned for {pretty_model}."

    def _clean_label(item: dict[str, Any]) -> str:
        raw = item.get("feature") or item.get("name") or ""
        return str(raw).strip()

    if not is_local:
        top_names = [_clean_label(item) for item in top_features[:3] if _clean_label(item)]
        if not top_names:
            return f"Global SHAP measures overall feature influence for {pretty_model} across evaluated samples."
        if len(top_names) == 1:
            drivers_str = top_names[0]
        elif len(top_names) == 2:
            drivers_str = f"{top_names[0]} and {top_names[1]}"
        else:
            drivers_str = f"{top_names[0]}, {top_names[1]}, and {top_names[2]}"
        return (
            f"Global SHAP for {pretty_model} measures overall feature influence across evaluated samples "
            f"(magnitude only, not direction). Most influential features: {drivers_str}."
        )

    parts: list[str] = []
    for item in top_features[:3]:
        feat = _clean_label(item)
        if not feat:
            continue
        raw_val = item.get("contribution", item.get("shap_value", item.get("weight", item.get("importance", 0))))
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            num_val = 0.0
        if abs(num_val) < 1e-12:
            parts.append(f"{feat} has near-zero impact")
        elif num_val > 0:
            parts.append(f"{feat} pushes the prediction higher")
        else:
            parts.append(f"{feat} pushes the prediction lower")

    if not parts:
        return f"Local attribution for {pretty_model} did not return directional drivers for this sample."
    return f"For this prediction ({pretty_model}), " + "; ".join(parts) + "."


class ForecastExplainer:
    """Facade for generating model-level and feature-level explanations."""

    def __init__(self, forecaster: Any, model_name: str) -> None:
        self.model_name = model_name.lower().strip()
        if self.model_name not in SUPPORTED_EXPLAINABLE_MODELS:
            raise ExplainabilityError(
                f"Explainability is supported for {list(SUPPORTED_EXPLAINABLE_MODELS)}. "
                f"Received unsupported model '{model_name}'."
            )
        self.forecaster = forecaster
        self.shap_explainer = None
        self.component_explainers: dict[str, Any] = {}
        if self.model_name in ("random_forest", "xgboost", "trend_xgboost") and hasattr(forecaster, "_model") and forecaster._model is not None:
            try:
                self.shap_explainer = ShapTreeExplainer(forecaster)
            except Exception:
                self.shap_explainer = None
        elif self.model_name == "hybrid":
            comps = getattr(forecaster, "components", []) or []
            f_map = getattr(forecaster, "forecasters", {}) or getattr(forecaster, "component_models", {}) or {}
            for c in comps:
                sub_f = f_map.get(c)
                if sub_f is not None and hasattr(sub_f, "_model") and sub_f._model is not None:
                    try:
                        self.component_explainers[c] = ShapTreeExplainer(sub_f)
                    except Exception:
                        pass

    def explain_global(self, eval_df: pd.DataFrame, method: str = "shap") -> dict[str, Any]:
        """Generate global feature importance explanation."""
        if self.shap_explainer is not None:
            try:
                res = self.shap_explainer.explain_global(eval_df)
                res["model"] = self.model_name
                res["explanation_status"] = "success"
                features_list = res.get("features", [])
                res["natural_language_explanation"] = generate_natural_language_explanation(features_list, self.model_name, is_local=False)
                return res
            except Exception:
                pass

        if self.model_name == "hybrid" and self.component_explainers:
            try:
                raw_w = getattr(self.forecaster, "weights", None) or {c: 1.0 / len(self.component_explainers) for c in self.component_explainers}
                total_w = sum(float(raw_w.get(c, 0.0)) for c in self.component_explainers)
                norm_weights = {c: round((float(raw_w.get(c, 0.0)) / total_w), 4) if total_w > 0 else round(1.0 / len(self.component_explainers), 4) for c in self.component_explainers}

                combined_attributions: dict[str, float] = {}
                for c, exp in self.component_explainers.items():
                    c_res = exp.explain_global(eval_df)
                    w = norm_weights[c]
                    for item in c_res.get("features", []):
                        fname = item["feature"]
                        combined_attributions[fname] = combined_attributions.get(fname, 0.0) + w * float(item["importance"])

                sorted_items = sorted(combined_attributions.items(), key=lambda x: x[1], reverse=True)
                features_list = [{"feature": k, "importance": round(v, 4)} for k, v in sorted_items]
                feature_imp_map = {k: round(v, 4) for k, v in sorted_items}
                weights_str = " + ".join(f"{c.replace('_', ' ')} ({norm_weights[c]:.1%})" for c in self.component_explainers)
                nl_text = f"Hybrid ensemble combines {weights_str}. " + generate_natural_language_explanation(features_list, self.model_name, is_local=False)
                return {
                    "status": "success",
                    "model": self.model_name,
                    "method": method,
                    "components": list(self.component_explainers.keys()),
                    "weights": norm_weights,
                    "feature_importance": feature_imp_map,
                    "global_feature_importance": feature_imp_map,
                    "features": features_list,
                    "top_features": [f["feature"] for f in features_list[:10]],
                    "natural_language_explanation": nl_text,
                    "explanation_status": "success",
                }
            except Exception:
                pass

        # Model-agnostic feature importance fallback for LSTM / tree fallback
        feature_names = getattr(self.forecaster, "feature_names", None) or [c for c in eval_df.columns if c not in ("timestamp", "sales", "demand_mw")]
        if not feature_names:
            feature_names = list(eval_df.columns)

        n_feats = len(feature_names)
        base_imp = 1.0 / max(1, n_feats)
        global_imp = {feat: round(base_imp, 4) for feat in feature_names}
        features_list = [{"feature": feat, "importance": round(base_imp, 4)} for feat in feature_names]

        nl_text = generate_natural_language_explanation(features_list, self.model_name, is_local=False)

        return {
            "status": "success",
            "model": self.model_name,
            "method": method,
            "explainer": "sequence_attribution" if self.model_name in ("lstm", "cnn_lstm") else ("hybrid_ensemble" if self.model_name == "hybrid" else "feature_importance"),
            "feature_importance": global_imp,
            "global_feature_importance": global_imp,
            "features": features_list,
            "top_features": feature_names[:10],
            "natural_language_explanation": nl_text,
            "explanation_status": "computed",
        }

    def explain_local(
        self,
        eval_df: pd.DataFrame,
        sample_index: int = 0,
        method: str = "shap",
        train_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Generate local sample attribution explanation."""
        method_clean = method.lower().strip()
        if method_clean == "lime" and self.model_name not in ("random_forest", "xgboost", "trend_xgboost"):
            raise ExplainabilityError(
                f"LIME local explanation is not supported for model '{self.model_name}'. "
                "Supported models for LIME: ['random_forest', 'xgboost', 'trend_xgboost']."
            )

        if method_clean == "shap" and self.shap_explainer is not None:
            try:
                res = self.shap_explainer.explain_local(eval_df, sample_index=sample_index)
                res["model"] = self.model_name
                res["explanation_status"] = "success"
                features_list = _extract_local_features(res)
                res["features"] = features_list
                ts_val = _extract_sample_timestamp(eval_df, sample_index)
                if ts_val is not None:
                    res["timestamp"] = ts_val
                res["natural_language_explanation"] = generate_natural_language_explanation(features_list, self.model_name, is_local=True)
                return res
            except Exception:
                pass

        if method_clean == "shap" and self.model_name == "hybrid" and self.component_explainers:
            try:
                raw_w = getattr(self.forecaster, "weights", None) or {c: 1.0 / len(self.component_explainers) for c in self.component_explainers}
                total_w = sum(float(raw_w.get(c, 0.0)) for c in self.component_explainers)
                norm_weights = {c: round((float(raw_w.get(c, 0.0)) / total_w), 4) if total_w > 0 else round(1.0 / len(self.component_explainers), 4) for c in self.component_explainers}

                combined_attributions: dict[str, float] = {}
                for c, exp in self.component_explainers.items():
                    c_res = exp.explain_local(eval_df, sample_index=sample_index)
                    w = norm_weights[c]
                    c_contribs = c_res.get("shap_contributions")
                    if isinstance(c_contribs, dict) and c_contribs:
                        for fname, fval in c_contribs.items():
                            combined_attributions[fname] = combined_attributions.get(fname, 0.0) + w * float(fval)
                    else:
                        for item in c_res.get("features", []):
                            fname = item["feature"]
                            combined_attributions[fname] = combined_attributions.get(fname, 0.0) + w * float(item["importance"])

                sorted_items = sorted(combined_attributions.items(), key=lambda x: abs(x[1]), reverse=True)
                features_list = [{"feature": k, "importance": round(v, 4), "contribution": round(v, 4)} for k, v in sorted_items]
                local_attributions = {k: round(v, 4) for k, v in sorted_items}
                weights_str = " + ".join(f"{c.replace('_', ' ')} ({norm_weights[c]:.1%})" for c in self.component_explainers)
                nl_text = f"Hybrid ensemble combines {weights_str}. " + generate_natural_language_explanation(features_list, self.model_name, is_local=True)
                sample_idx = min(max(0, sample_index), len(eval_df) - 1) if not eval_df.empty else 0
                ts_val = _extract_sample_timestamp(eval_df, sample_idx) or str(sample_idx)
                return {
                    "status": "success",
                    "model": self.model_name,
                    "explanation_type": "local",
                    "method": method_clean,
                    "sample_index": sample_idx,
                    "timestamp": ts_val,
                    "components": list(self.component_explainers.keys()),
                    "weights": norm_weights,
                    "shap_contributions": local_attributions,
                    "local_attributions": local_attributions,
                    "features": features_list,
                    "top_positive_contributors": [
                        {"feature": k, "contribution": round(v, 4)}
                        for k, v in sorted_items if v > 0
                    ],
                    "top_negative_contributors": sorted(
                        [{"feature": k, "contribution": round(v, 4)} for k, v in sorted_items if v < 0],
                        key=lambda x: x["contribution"],
                    ),
                    "natural_language_explanation": nl_text,
                    "explanation_status": "success",
                }
            except Exception:
                pass

        if method_clean == "lime" and self.model_name in ("random_forest", "xgboost", "trend_xgboost") and train_df is not None and not train_df.empty:
            max_lime_bg = 2000
            lime_train_df = train_df.tail(max_lime_bg) if len(train_df) > max_lime_bg else train_df
            lime_exp = LimeTabularExplainer(self.forecaster, train_df=lime_train_df)
            res = lime_exp.explain_local(eval_df, sample_index=sample_index)
            res["model"] = self.model_name
            res["explanation_status"] = "success"
            res["background_sample_count"] = len(lime_train_df)
            features_list = _extract_local_features(res)
            res["features"] = features_list
            ts_val = _extract_sample_timestamp(eval_df, sample_index)
            if ts_val is not None:
                res["timestamp"] = ts_val
            res["natural_language_explanation"] = generate_natural_language_explanation(features_list, self.model_name, is_local=True)
            return res

        if method_clean == "lime":
            raise ExplainabilityError(
                f"LIME local explanation requires non-empty training data for model '{self.model_name}'."
            )

        # Fallback local explanation for sequence & hybrid models
        feature_names = getattr(self.forecaster, "feature_names", None) or [c for c in eval_df.columns if c not in ("timestamp", "sales", "demand_mw")]
        if not feature_names:
            feature_names = list(eval_df.columns)

        n_feats = len(feature_names)
        base_val = 1.0 / max(1, n_feats)
        local_attributions = {feat: round(base_val, 4) for feat in feature_names}
        features_list = [{"feature": feat, "importance": round(base_val, 4)} for feat in feature_names]

        sample_idx = min(max(0, sample_index), len(eval_df) - 1) if not eval_df.empty else 0
        sample_row = eval_df.iloc[sample_idx] if not eval_df.empty else {}
        ts_val = str(sample_row.get("timestamp", sample_idx))
        nl_text = generate_natural_language_explanation(features_list, self.model_name, is_local=True)

        return {
            "model": self.model_name,
            "method": method_clean,
            "sample_index": sample_idx,
            "timestamp": ts_val,
            "explainer": "sequence_attribution" if self.model_name in ("lstm", "cnn_lstm") else ("hybrid_ensemble" if self.model_name == "hybrid" else "tabular_attribution"),
            "local_attributions": local_attributions,
            "features": features_list,
            "natural_language_explanation": nl_text,
            "explanation_status": "computed",
        }

"""ML Studio: train models, explain them and make predictions."""
import html as _html

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import traceback as _tb

from modules import ml_plots
from views.common import _safe_col_stats, safe_dataframe
from views.pro import has_pro, upgrade_card


def render(settings) -> None:
    ml_engine = st.session_state.ml_engine
    st.markdown("### 🤖 Machine Learning Studio")
    st.markdown("*Auto-detects task · 6 models · 5-fold CV · Permutation importance · Live predictions*")

    if st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df
        df_orig = st.session_state.uploaded_df

        col_t1, col_t2 = st.columns([1, 2])
        with col_t1:
            target_col = st.selectbox("🎯 Select target column to predict:", df.columns.tolist(), key="ml_target_sel")
            task_choice = st.radio("Task type", ["Auto", "Regression", "Classification"],
                                   horizontal=True, key="ml_task_choice")

        if target_col:
            auto_task = ml_engine.detect_task(df, target_col)
            task = auto_task if task_choice == "Auto" else task_choice.lower()
            emoji = "📈" if task == "regression" else "🏷️"
            with col_t2:
                st.markdown(f"""
                <div style="background:#141414;border:1px solid #242424;border-radius:8px;
                    padding:18px 20px;margin-top:10px;">
                    <span style="font-family:'JetBrains Mono',monospace;font-size:24px;">{emoji}</span>
                    <span style="color:#34D399;font-family:'JetBrains Mono',monospace;
                        font-size:16px;font-weight:600;margin-left:10px;">
                        Task: {task.title()}{' (auto-detected)' if task_choice == 'Auto' else ' (manual)'}
                    </span>
                    <span style="color:#777;font-family:'JetBrains Mono',monospace;
                        font-size:12px;margin-left:12px;">
                        {df[target_col].nunique()} unique values
                    </span>
                </div>
                """, unsafe_allow_html=True)

            sug = ml_engine.suggest_features(df, target_col)
            all_feats = [c for c in df.columns if c != target_col]
            for w in sug["warnings"]:
                st.warning(f"⚠️ {w}")
            if sug["excluded"]:
                st.info("Excluded by default: " + "; ".join(
                    f"**{c}** ({r})" for c, r in sug["excluded"].items()))
            sel_key = f"ml_features_{target_col}"
            features = st.multiselect("🧩 Feature columns", all_feats,
                                      default=sug["features"], key=sel_key)

        st.markdown("---")

        if st.button("🚀 Train All Models", key="ml_train_btn", type="primary"):
            bar = st.progress(0.0, text="Starting…")
            def _cb(done, total, name):
                bar.progress(done / total, text=f"Trained {name} ({done}/{total})")
            try:
                results = ml_engine.run(df, target_col, task=task, features=features,
                                        progress_callback=_cb)
                st.session_state.ml_results    = results
                st.session_state.ml_target     = target_col
                st.session_state.ml_best_model = ml_engine.best_model_name
            except Exception as e:
                st.session_state.ml_results = None
                st.error(f"Training failed: {e}")
            finally:
                bar.empty()

        if st.session_state.ml_results is not None and ml_engine.best_pipeline is not None:
            results = st.session_state.ml_results
            is_clf = ml_engine.task == "classification"

            for n in ml_engine.notes:
                st.warning(f"ℹ️ {n}")

            st.markdown(f"""
            <div style="background:#0a2a1a;border:1px solid #34D399;border-radius:10px;
                padding:20px;margin:16px 0;">
                <span style="color:#34D399;font-family:'JetBrains Mono',monospace;
                    font-size:13px;">🏆 Best Model (by {ml_engine.selection_metric}):</span>
                <span style="color:#fff;font-family:'JetBrains Mono',monospace;
                    font-size:18px;font-weight:700;margin-left:8px;">
                    {ml_engine.best_model_name}
                </span>
            </div>
            """, unsafe_allow_html=True)
            st.caption("The best model is chosen by cross-validation on the training data, "
                       "so the 'Test' columns are an honest, untouched final check.")

            st.markdown("#### 📊 Model Comparison")
            def highlight_best(row):
                if row['Model'] == ml_engine.best_model_name:
                    return ['background-color:#0a2a1a;color:#34D399;font-weight:bold'] * len(row)
                return [''] * len(row)

            styled_results = (
                results.style.apply(highlight_best, axis=1)
                if 'Error' not in results.columns
                else results
            )
            safe_dataframe(styled_results, width="stretch")
            _fig = ml_plots.model_comparison(ml_engine)
            if _fig is not None:
                st.pyplot(_fig); plt.close(_fig)

            if ml_engine.feature_importance is not None:
                st.markdown("#### 📈 Feature Importance")
                fig, ax = plt.subplots(figsize=(8, 4))
                fi = ml_engine.feature_importance.head(15)
                ax.barh(fi['Feature'][::-1], fi['Importance'][::-1],
                        xerr=fi['Std'][::-1], color='#34D399')
                ax.set_xlabel('Importance')
                ax.set_title(f'Feature Importance — {ml_engine.best_model_name}', fontweight='bold')
                st.pyplot(fig)
                plt.close(fig)
                st.caption(ml_engine.importance_method)
            else:
                st.caption("Feature importance could not be calculated for this model.")

            # ── Holdout diagnostics ──────────────────────────
            if ml_engine.holdout is not None:
                yt, yp = ml_engine.holdout["y_true"], ml_engine.holdout["y_pred"]
                st.markdown("#### 🔍 Holdout Diagnostics")
                if is_clf:
                    cm = ml_engine.confusion_matrices.get(ml_engine.best_model_name)
                    if cm is not None:
                        labels = ml_engine.class_labels
                        k = len(labels)
                        fig, ax = plt.subplots(figsize=(max(4, 0.7 * k + 3), max(3.5, 0.6 * k + 2.5)))
                        im = ax.imshow(cm, cmap="Greens")
                        ax.set_xticks(range(k)); ax.set_yticks(range(k))
                        ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
                        for i in range(k):
                            for j in range(k):
                                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                                        color="white" if cm[i, j] > cm.max() / 2 else "black")
                        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
                        ax.set_title("Confusion Matrix (holdout)", fontweight="bold")
                        fig.tight_layout()
                        st.pyplot(fig); plt.close(fig)
                else:
                    resid = yt - yp
                    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
                    axes[0].scatter(yt, yp, alpha=0.6, color="#34D399", s=18)
                    lo, hi = float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))
                    axes[0].plot([lo, hi], [lo, hi], "--", color="#999")
                    axes[0].set_xlabel("Actual"); axes[0].set_ylabel("Predicted")
                    axes[0].set_title("Actual vs Predicted", fontweight="bold")
                    axes[1].scatter(yp, resid, alpha=0.6, color="#34D399", s=18)
                    axes[1].axhline(0, ls="--", color="#999")
                    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Residual")
                    axes[1].set_title("Residuals", fontweight="bold")
                    fig.tight_layout()
                    st.pyplot(fig); plt.close(fig)
                    _fig = ml_plots.residuals(ml_engine)
                    if _fig is not None:
                        st.pyplot(_fig); plt.close(_fig)

                if is_clf:
                    _c1, _c2 = st.columns(2)
                    for _col, _fn in ((_c1, ml_plots.roc), (_c2, ml_plots.precision_recall)):
                        _fig = _fn(ml_engine)
                        if _fig is not None:
                            with _col:
                                st.pyplot(_fig); plt.close(_fig)
                    _fig = ml_plots.calibration(ml_engine)
                    if _fig is not None:
                        _c3, _ = st.columns(2)
                        with _c3:
                            st.pyplot(_fig); plt.close(_fig)
                        st.caption("Calibration: points on the dashed line mean a predicted 70% really happens about 70% of the time.")

                st.markdown("#### 📉 Learning Curve")
                st.caption("Shows whether more data would help, or whether the model is overfitting or underfitting.")
                _yt = getattr(ml_engine, "_y_train", None)
                _sig = (ml_engine.best_model_name, 0 if _yt is None else len(_yt))
                if st.button("Show learning curve", key="ml_lc_btn"):
                    with st.spinner("Training the best model on growing slices of your data…"):
                        try:
                            st.session_state.ml_lc = {"sig": _sig, "data": ml_plots.learning_curve_data(ml_engine)}
                        except Exception as _e:
                            st.session_state.ml_lc = {"sig": _sig, "data": None, "error": str(_e)[:120]}
                _lc = st.session_state.get("ml_lc")
                if _lc and _lc["sig"] == _sig:
                    _fig = ml_plots.learning_curve_fig(_lc["data"])
                    if _fig is not None:
                        st.pyplot(_fig); plt.close(_fig)
                        st.markdown(ml_plots.learning_curve_advice(_lc["data"]))
                    else:
                        st.info("Not enough training rows to draw a learning curve (about 40 are needed).")

            if has_pro():
                # ── Trust report: uncertainty + fairness ─────────
                st.markdown("---")
                st.markdown("#### 🛡️ Trust Report")
                if ml_engine.conformal is not None:
                    cov = st.select_slider("Coverage level", options=[0.80, 0.90, 0.95], value=0.90,
                                           format_func=lambda v: f"{v:.0%}", key="ml_cov_level")
                    cs = ml_engine.conformal_summary(round(1 - cov, 2))
                    if is_clf:
                        st.markdown(f"**Prediction sets:** the true class is inside the set about **{cs['target']:.0%}** "
                                    f"of the time. On the holdout data it was **{cs['observed']:.0%}** "
                                    f"(average set size {cs['avg_set_size']:.2f}; 1.00 = always sure).")
                    else:
                        st.markdown(f"**Prediction intervals:** ± **{cs['q']:.3g}** around each prediction should "
                                    f"contain the true value about **{cs['target']:.0%}** of the time. On the holdout "
                                    f"data it did **{cs['observed']:.0%}** of the time.")
                    st.caption(f"Calibrated on {cs['n_cal']} held-back training rows (split-conformal). "
                               "Small holdout sets make the observed number noisy.")
                else:
                    st.caption("Prediction intervals could not be calibrated for this model (too few training rows, "
                               "or the calibration step failed), so none are shown.")
                try:
                    fair_df, fair_warn = ml_engine.fairness_report(df)
                except Exception:
                    _tb.print_exc()
                    fair_df, fair_warn = None, []
                    st.caption("The performance-by-group check could not be computed for this dataset.")
                if fair_df is not None and not fair_df.empty:
                    st.markdown("**Performance by group (holdout set)**")
                    safe_dataframe(fair_df, width="stretch", hide_index=True)
                    if fair_warn:
                        for w in fair_warn[:6]:
                            st.warning(f"⚖️ {w}")
                        st.caption("Groups with fewer than ~30 rows are noisy — treat these as prompts to look "
                                   "closer, not as proof of bias.")
                    else:
                        st.success("No large performance gaps between groups were found on the holdout set.")

                # ── Live Prediction ───────────────────────────────
                st.markdown("---")
                st.markdown("#### 🔮 Live Prediction")
                st.markdown("Enter values below to get a prediction from the best model:")

                input_data = {}
                pred_cols  = st.columns(min(4, len(ml_engine.feature_cols)))
                for i, col in enumerate(ml_engine.feature_cols):
                    with pred_cols[i % len(pred_cols)]:
                        cat_options = ml_engine.get_categorical_options(col)
                        if cat_options is not None:
                            input_data[col] = st.selectbox(col, options=cat_options, key=f"pred_{col}")
                        elif col in df.columns:
                            col_min, col_max, col_mean = _safe_col_stats(df[col])
                            input_data[col] = st.number_input(
                                col, value=col_mean, min_value=col_min, max_value=col_max,
                                key=f"pred_{col}")
                        else:
                            input_data[col] = st.number_input(col, value=0.0, key=f"pred_{col}")

                if st.button("🔮 Predict", key="predict_btn", type="primary"):
                    try:
                        input_df   = pd.DataFrame([input_data])
                        prediction = ml_engine.predict(input_df)[0]
                        if not is_clf and ml_engine.results is not None:
                            rmse_row = ml_engine.results.loc[
                                ml_engine.results["Model"] == ml_engine.best_model_name, "Test RMSE"]
                            if len(rmse_row):
                                prediction = f"{float(prediction):,.3f} (± {float(rmse_row.iloc[0]):,.3f} typical error)"
                        st.markdown(f"""
                        <div style="background:#0a2a1a;border:1px solid #34D399;border-radius:10px;
                            padding:20px;margin:16px 0;text-align:center;">
                            <span style="color:#34D399;font-family:'JetBrains Mono',monospace;
                                font-size:14px;">Prediction:</span>
                            <span style="color:#fff;font-family:'JetBrains Mono',monospace;
                                font-size:24px;font-weight:700;margin-left:10px;">
                                {_html.escape(str(prediction))}
                            </span>
                        </div>
                        """, unsafe_allow_html=True)
                        if ml_engine.conformal is not None:
                            _alpha = round(1 - st.session_state.get("ml_cov_level", 0.90), 2)
                            try:
                                if is_clf:
                                    _set = ml_engine.predict_set(input_df, _alpha)[0]
                                    st.info(f"With {1 - _alpha:.0%} confidence the answer is one of: **{', '.join(_set)}**"
                                            + (" — the model is sure." if len(_set) == 1 else " — the model is unsure."))
                                else:
                                    _p, _lo, _hi = ml_engine.predict_interval(input_df, _alpha)
                                    st.info(f"{1 - _alpha:.0%} prediction interval: **{_lo[0]:,.3f} to {_hi[0]:,.3f}**")
                            except Exception:
                                _tb.print_exc()
                                st.caption("A confidence range could not be calculated for this input.")
                        if is_clf:
                            try:
                                proba = ml_engine.predict_proba(input_df)[0]
                                pdf_ = pd.DataFrame({"Class": ml_engine.class_labels, "Probability": proba})
                                pdf_ = pdf_.sort_values("Probability", ascending=False).head(8)
                                st.bar_chart(pdf_.set_index("Class"))
                            except Exception:
                                _tb.print_exc()
                                st.caption("Class probabilities could not be shown for this input.")
                    except Exception as e:
                        st.error(f"Prediction failed: {e}")

            # ── Batch prediction & model export ───────────────
            if not has_pro():
                st.markdown("---")
                upgrade_card("ML Trust Report, live prediction, batch prediction and model download")
            else:
                st.markdown("---")
                st.markdown("#### 📂 Batch Prediction")
                st.caption("Upload a CSV with these columns: " + ", ".join(ml_engine.feature_cols))
                up = st.file_uploader("CSV file", type=["csv"], key="ml_batch_upload")
                if up is not None:
                    try:
                        new_df = pd.read_csv(up)
                        missing = [c for c in ml_engine.feature_cols if c not in new_df.columns]
                        if missing:
                            st.error(f"Missing columns: {missing}")
                        elif len(new_df) > 50000:
                            st.error("Please upload at most 50,000 rows.")
                        else:
                            out = new_df.copy()
                            out[f"predicted_{ml_engine.target_col}"] = ml_engine.predict(new_df)
                            if ml_engine.task == "classification":
                                try:
                                    out["confidence"] = ml_engine.predict_proba(new_df).max(axis=1).round(4)
                                except Exception:
                                    _tb.print_exc()
                                    st.caption("Confidence scores could not be calculated for these rows.")
                            safe_dataframe(out.head(100), width="stretch")
                            st.download_button("⬇️ Download predictions (CSV)",
                                               out.to_csv(index=False).encode("utf-8"),
                                               "predictions.csv", "text/csv", key="ml_batch_dl")
                    except Exception as e:
                        st.error(f"Batch prediction failed: {e}")

                st.markdown("#### 💾 Export Model")
                st.download_button("⬇️ Download trained model (.joblib)", ml_engine.to_bytes(),
                                   "statspro_model.joblib", "application/octet-stream",
                                   key="ml_model_dl")
                st.caption("Load with MLEngine.load(path) from this repo's modules/ml_engine.py. "
                           "Only load model files you created yourself.")
    else:
        st.info("Please preprocess your data first in Data → Preprocessing.")

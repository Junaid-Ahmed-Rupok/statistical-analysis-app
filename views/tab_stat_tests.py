"""Statistics → Statistical Tests: run every test and show the result tables."""

import pandas as pd
import streamlit as st

from views.common import show_test_problems, _green, _color_vif, _color_effect, _color_fdr, _sig_col, _corr_col, safe_dataframe
from views.pro import has_pro, upgrade_card


def render(settings) -> None:
    analyzer = st.session_state.analyzer
    st.markdown("### 🧪 Comprehensive Statistical Testing")
    st.markdown("*Scale-aware tests · Effect sizes · FDR correction · OLS regression*")

    if st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df

        if st.button("🔬 Run Statistical Tests", key="run_stats_btn"):
            with st.spinner("Running statistical tests..."):
                stats_results = analyzer.run_all(df)
                st.session_state.stats_results = stats_results
                st.session_state.stats_problems = list(getattr(analyzer, "problems", []))
                st.session_state.insights  = None
                st.session_state.pdf_bytes = None

        if st.session_state.stats_results is not None:
            sr = st.session_state.stats_results
            show_test_problems(st.session_state.get("stats_problems") or [])

            with st.expander("📊 Normality Tests — Shapiro-Wilk · D'Agostino-Pearson · Anderson-Darling", expanded=True):
                norm = sr.get('normality', pd.DataFrame())
                if not norm.empty:
                    styled = norm.style.map(_green, subset=['Normal'])
                    if 'Sig. after FDR' in norm.columns:
                        styled = styled.map(_color_fdr, subset=['Sig. after FDR'])
                    safe_dataframe(styled, width="stretch")

            with st.expander("🔗 Correlation Analysis — Pearson & Spearman with Effect Sizes & FDR", expanded=True):
                corr_col_name = _corr_col(sr.get('pearson_correlation', pd.DataFrame()))
                col1, col2 = st.columns(2)
                for lbl, key, col in [
                    ("Pearson",  'pearson_correlation',  col1),
                    ("Spearman", 'spearman_correlation', col2),
                ]:
                    with col:
                        st.markdown(f"**{lbl}**")
                        cdf = sr.get(key, pd.DataFrame())
                        if not cdf.empty and corr_col_name in cdf.columns:
                            top    = cdf.nlargest(10, corr_col_name)
                            styled = top.style
                            if 'Effect Size' in top.columns:
                                styled = styled.map(_color_effect, subset=['Effect Size'])
                            if 'Sig. after FDR' in top.columns:
                                styled = styled.map(_color_fdr, subset=['Sig. after FDR'])
                            safe_dataframe(styled, width="stretch")

            _PRO_TESTS = {"anova", "mann_whitney", "levene"}
            _stats_locked = False
            for name, key, extra_cols in [
                ("📐 Chi-Square Independence Test + Cramér's V Effect Size", 'chi_square',   ['Effect Size']),
                ("📏 One-Way ANOVA + Eta-Squared (η²) Effect Size",          'anova',        ['Effect Size']),
                ("📉 Mann-Whitney U Test + Rank-Biserial Correlation",        'mann_whitney', ['Effect Size']),
                ("⚖️ Levene's Test — Equality of Variances",                 'levene',       []),
            ]:
                df_test = sr.get(key, pd.DataFrame())
                if not df_test.empty:
                    if key in _PRO_TESTS and not has_pro():
                        with st.expander("🔒 " + name, expanded=False):
                            st.caption("Pro feature. Unlock it with a key (see below).")
                        _stats_locked = True
                        continue
                    with st.expander(name, expanded=False):
                        sig_c  = _sig_col(df_test)
                        styled = df_test.style.map(_green, subset=[sig_c]) if sig_c in df_test.columns else df_test.style
                        for ec in extra_cols:
                            if ec in df_test.columns:
                                styled = styled.map(_color_effect, subset=[ec])
                        safe_dataframe(styled, width="stretch")

            vif = sr.get('vif', pd.DataFrame())
            if not vif.empty and not has_pro():
                with st.expander("🔒 🏗️ Multicollinearity Analysis — VIF Scores + Condition Number (κ)", expanded=False):
                    st.caption("Pro feature. Unlock it with a key (see below).")
                _stats_locked = True
            elif not vif.empty:
                with st.expander("🏗️ Multicollinearity Analysis — VIF Scores + Condition Number (κ)", expanded=False):
                    styled = vif.style.map(_color_vif, subset=['VIF'])
                    if 'κ Risk' in vif.columns:
                        styled = styled.map(
                            lambda v: ('color:#C0392B;font-weight:700' if v == 'High' else
                                       'color:#F0A500'                  if v == 'Moderate' else
                                       'color:#1E8449'),
                            subset=['κ Risk'])
                    safe_dataframe(styled, width="stretch")
                    if 'Condition Number (κ)' in vif.columns:
                        kappa  = vif['Condition Number (κ)'].iloc[0]
                        k_risk = vif['κ Risk'].iloc[0]
                        k_color = ('#C0392B' if k_risk == 'High' else
                                   '#F0A500'  if k_risk == 'Moderate' else '#1E8449')
                        st.markdown(f"""
                        <div style="background:white;padding:16px;border-radius:8px;
                            border-left:4px solid {k_color};margin-top:12px;">
                            <strong>Condition Number κ = {kappa:.2f}</strong> — {k_risk} risk
                        </div>
                        """, unsafe_allow_html=True)

            reg_df    = sr.get('regression', pd.DataFrame())
            ols_stats = sr.get('ols_model_stats', {})
            if not reg_df.empty and ols_stats and not has_pro():
                with st.expander("🔒 📈 OLS Regression — R², Adj. R², F, AIC, BIC and coefficients", expanded=False):
                    st.caption("Pro feature. Unlock it with a key (see below).")
                _stats_locked = True
            elif not reg_df.empty and ols_stats:
                with st.expander(f"📈 OLS Regression — Predicting: {ols_stats.get('Target', '')} | R²={ols_stats.get('R²', 0):.3f}", expanded=True):
                    m = ols_stats
                    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
                    mc1.metric("R²",      f"{m.get('R²', 0):.4f}")
                    mc2.metric("Adj. R²", f"{m.get('Adj. R²', 0):.4f}")
                    mc3.metric("F",       f"{m.get('F-Statistic', 0):.3f}")
                    mc4.metric("AIC",     f"{m.get('AIC', 0):.1f}")
                    mc5.metric("BIC",     f"{m.get('BIC', 0):.1f}")
                    sig_c  = _sig_col(reg_df)
                    styled = reg_df.style.map(_green, subset=[sig_c])
                    if 'Sig. after FDR' in reg_df.columns:
                        styled = styled.map(_color_fdr, subset=['Sig. after FDR'])
                    safe_dataframe(styled, width="stretch")
            if _stats_locked:
                upgrade_card("Advanced statistical tests (ANOVA, Mann-Whitney, Levene, VIF, OLS regression)")
    else:
        st.info("Please preprocess your data in Data → Preprocessing first.")

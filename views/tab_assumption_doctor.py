"""Statistics → Assumption Doctor: check each test's assumptions and suggest safer tests."""

import streamlit as st

from views.common import safe_dataframe, _advisor_tables
from views.pro import has_pro, upgrade_card


def render(settings) -> None:
    st.markdown("### 🩺 Assumption Doctor")
    st.markdown("*Checks the assumptions behind every test, switches to a safer one when they fail, "
                "and tells you why — in plain English.*")
    if st.session_state.cleaned_df is None:
        st.info("Please preprocess your data first in Data → Preprocessing.")
    else:
        g_tbl, c_tbl = _advisor_tables(st.session_state.cleaned_df)
        if g_tbl.empty and c_tbl.empty:
            st.info("Need at least two numeric columns, or a numeric column and a categorical column "
                    "with 2–10 groups, to compare.")
        if not g_tbl.empty:
            st.markdown("#### Group comparisons")
            n_switch = int((~g_tbl["Assumptions OK"]).sum())
            st.caption(f"{len(g_tbl)} comparisons · {n_switch} needed a safer test than the classic ANOVA. "
                       "P-values are adjusted for multiple testing (Benjamini-Hochberg).")
            show = g_tbl[["Numeric Variable", "Grouping Variable", "Recommended Test", "Statistic",
                          "P-Value", "P-Value (FDR)", "Effect Size", "Effect Measure", "Effect Label",
                          "Sig. after FDR"]]
            _pcfg = {c: st.column_config.NumberColumn(format="%.4f") for c in ("P-Value", "P-Value (FDR)", "Statistic", "Effect Size")}
            safe_dataframe(show if has_pro() else show.head(3), width="stretch", hide_index=True, column_config=_pcfg)
            if not has_pro() and len(show) > 3:
                st.info(f"Showing 3 of {len(show)} comparisons. Pro shows them all, with the reason for each test choice.")
                upgrade_card("Full Assumption Doctor results")
            if has_pro():
                with st.expander("Why was each test chosen?"):
                    for _, r in g_tbl.iterrows():
                        st.markdown(f"**{r['Numeric Variable']} by {r['Grouping Variable']}** — {r['Why']}")
        if not c_tbl.empty:
            st.markdown("#### Correlations")
            safe_dataframe((c_tbl if has_pro() else c_tbl.head(3))[["Variable 1", "Variable 2", "Recommended", "r", "P-Value",
                                "P-Value (FDR)", "Effect Label", "Sig. after FDR"]],
                         width="stretch", hide_index=True,
                         column_config={c: st.column_config.NumberColumn(format="%.4f")
                                        for c in ("r", "P-Value", "P-Value (FDR)")})
            if not has_pro() and len(c_tbl) > 3:
                st.info(f"Showing 3 of {len(c_tbl)} correlations.")
                upgrade_card("Full Assumption Doctor results")
            if has_pro():
                with st.expander("Why Pearson or Spearman?"):
                    for _, r in c_tbl.iterrows():
                        st.markdown(f"**{r['Variable 1']} ~ {r['Variable 2']}** — {r['Why']}")

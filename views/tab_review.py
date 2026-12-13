"""Statistics → Statistician Review: a critical review of the analysis."""

import numpy as np
import streamlit as st

from modules import review
from views.common import safe_dataframe
from views.pro import has_pro, upgrade_card


def render(settings) -> None:
    st.markdown("## 🧑‍🏫 Statistician Review")
    st.caption("The questions a senior statistician asks before trusting any p-value: is the data independent, "
               "is the sample big enough, does the model fit, is anything hiding in the groups?")
    if st.session_state.cleaned_df is None:
        st.info("Run **Preprocessing** first, then come back here.")
    else:
        _rdf = st.session_state.cleaned_df
        _rnum = [c for c in _rdf.select_dtypes(include=[np.number]).columns if _rdf[c].nunique() > 2]
        _rtarget = st.selectbox("Outcome variable for model checks", _rnum, index=len(_rnum) - 1,
                                key="review_target") if len(_rnum) >= 2 else None
        rv = review.review(_rdf, _rtarget)
        sev_icon = {"High": "🔴", "Medium": "🟠", "Low": "🟡", "OK": "🟢"}
        (st.error if rv["counts"].get("High") else st.warning if rv["counts"].get("Medium") else st.success)(rv["verdict"])
        if not has_pro():
            st.info(f"{len(rv['findings'])} finding(s) were detected. Pro shows what each one means and what to do about it, plus the sample-size planner.")
            upgrade_card("Statistician Review details")
        else:
            for _, r in rv["findings"].iterrows():
                with st.expander(f"{sev_icon[r['Severity']]} {r['Severity']} · {r['Area']} · {r['Finding']}",
                                 expanded=r["Severity"] == "High"):
                    st.markdown(f"**Why it matters.** {r['Why it matters']}")
                    st.markdown(f"**What to do.** {r['What to do']}")

            st.markdown("### What can this data actually detect?")
            st.caption("Smallest effect each comparison could find with 80% power at α = .05. "
                       "A non-significant result only means 'no effect' if the data could have seen one.")
            safe_dataframe(rv["power"], width="stretch", hide_index=True)

            st.markdown("### Plan a study: how many observations do I need?")
            pc1, pc2, pc3, pc4 = st.columns(4)
            kind_label = pc1.selectbox("Comparison", ["Two groups (t-test)", "3+ groups (ANOVA)", "Correlation"], key="pw_kind")
            _k = {"Two groups (t-test)": "t", "3+ groups (ANOVA)": "anova", "Correlation": "corr"}[kind_label]
            _def = {"t": 0.5, "anova": 0.25, "corr": 0.3}[_k]
            _unit = {"t": "Cohen's d", "anova": "Cohen's f", "corr": "|r|"}[_k]
            eff = pc2.number_input(f"Expected effect ({_unit})", 0.05, 0.99 if _k == "corr" else 3.0, _def, 0.05, key="pw_eff")
            pwr = pc3.slider("Power", 0.5, 0.99, 0.8, 0.01, key="pw_pow")
            grp = pc4.number_input("Groups", 3, 10, 3, key="pw_grp", disabled=_k != "anova")
            need = review.sample_size(_k, eff, pwr, groups=int(grp))
            st.success(f"You need about **{int(need):,}** {'observations in total' if _k == 'corr' else 'per group'} "
                       f"to detect {_unit} = {eff:g} with {pwr:.0%} power at α = .05.")
            st.caption("Rule of thumb for the expected effect: small / medium / large is d = 0.2 / 0.5 / 0.8, "
                       "f = 0.1 / 0.25 / 0.4, r = 0.1 / 0.3 / 0.5. Use the smallest effect that would still matter.")
            st.caption("These are screening checks, not a substitute for knowing how the data was collected.")

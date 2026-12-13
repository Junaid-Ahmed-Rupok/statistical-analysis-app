"""Statistics → Write-up: the thesis-ready results text and the reproduce script."""

import streamlit as st

from modules import writeup, seal
from views.common import _advisor_tables
from views.pro import has_pro, upgrade_card


def render(settings) -> None:
    st.markdown("### ✍️ Thesis-ready Write-up")
    st.markdown("*APA-style Methods and Results paragraphs, plus a script that reproduces every number.*")
    if st.session_state.cleaned_df is None or st.session_state.stats_results is None:
        st.info("Run **Preprocessing** and **Statistical Tests** first, then come back here.")
    else:
        _df = st.session_state.cleaned_df
        g_tbl, c_tbl = _advisor_tables(_df)
        wu = writeup.build_writeup(_df, st.session_state.stats_results, g_tbl, c_tbl)
        if not has_pro():
            st.markdown("#### Methods (preview)")
            st.write(wu["methods"][:300].rsplit(" ", 1)[0] + " …")
            upgrade_card("Thesis-ready write-up and reproduce script")
        else:
            st.markdown("#### Methods")
            st.write(wu["methods"])
            for section, sentences in wu["results"].items():
                st.markdown(f"#### Results — {section}")
                st.write(" ".join(sentences))
            st.caption("This is a draft. Check each statement against your research question and study "
                       "design before using it; automated analysis cannot judge causality.")
            d1, d2, d3 = st.columns(3)
            d1.download_button("⬇️ Write-up (Markdown)", wu["markdown"].encode("utf-8"),
                               "statspro_writeup.md", "text/markdown", key="wu_md_dl", width="stretch")
            if has_pro():
                d2.download_button("⬇️ Cleaned data (CSV)", seal.csv_bytes(_df),
                                   "cleaned_data.csv", "text/csv", key="wu_csv_dl", width="stretch")
            if has_pro():
                script = writeup.build_script(_df.columns, st.session_state.stats_results, g_tbl, c_tbl)
                d3.download_button("⬇️ Reproduce script (.py)", script.encode("utf-8"),
                                   "reproduce.py", "text/x-python", key="wu_py_dl", width="stretch")
                st.caption("Put `reproduce.py` next to `cleaned_data.csv` and run `python reproduce.py cleaned_data.csv` "
                           "to recompute every reported p-value.")
            else:
                upgrade_card("Reproducible script export")

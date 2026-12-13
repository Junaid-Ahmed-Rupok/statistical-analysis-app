"""Report & About → About: the developer card and contact links."""
from pathlib import Path

import streamlit as st

from modules import licensing


def render(settings) -> None:
    st.markdown("### 👨‍💻 About the Developer")
    _photo = Path(__file__).parent.parent / "assets" / "developer.jpg"
    _photo_html = ""
    if _photo.exists():
        import base64 as _b64
        _photo_html = ('<img alt="Sarder Junaid Ahmed" src="data:image/jpeg;base64,'
                       + _b64.b64encode(_photo.read_bytes()).decode() + '" '
                       'class="sp-dev-photo" style="width:132px;height:132px;border-radius:50%;object-fit:cover;'
                       'border:3px solid #34D399;float:right;margin:0 0 12px 24px;">')
    st.markdown(f"""
    <div style="background:#141414;border:1px solid #242424;border-radius:10px;padding:28px;overflow:hidden;">
        {_photo_html}
        <div style="color:#34D399;font-family:'JetBrains Mono',monospace;font-size:26px;font-weight:700;">
            Sarder Junaid Ahmed
        </div>
        <div style="color:#aaa;font-family:'JetBrains Mono',monospace;font-size:14px;margin:6px 0 18px;">
            Research Assistant, CAIR — Southeast University, Dhaka &nbsp;·&nbsp; Dhaka, Bangladesh
        </div>
        <p style="color:#ddd;line-height:1.7;">
            Graduated from RUET (Rajshahi University of Engineering &amp; Technology) with a B.Sc. in Computer Science &amp; Engineering (2025). I work on causal machine
            learning and trustworthy AI: fairness, uncertainty quantification and reproducible
            research. StatsPro grew out of the belief that rigorous statistics should be
            accessible to anyone with a CSV file.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🔬 Research interests")
        st.markdown("- Causal machine learning\n- Trustworthy AI and fairness\n"
                    "- Uncertainty quantification\n- Reproducible research")
    with c2:
        st.markdown("#### 🛠️ Other projects")
        st.markdown("- **A-ICF** — Amortized Invariant Causal Fairness for clinical ML\n"
                    "- **DeepEnMap** — energy poverty risk mapping with deep learning\n"
                    "- **ReproHub** — verifies published statistical claims against raw data\n"
                    "- **Smart RAG Chatbot** — cited retrieval-augmented QA")

    st.markdown("#### 🔗 Connect")
    l1, l2, l3, l4 = st.columns(4)
    l1.link_button("GitHub", "https://github.com/Junaid-Ahmed-Rupok", width="stretch")
    l2.link_button("LinkedIn", "https://www.linkedin.com/in/sarder-junaid-ahmed-059b68240/", width="stretch")
    l3.link_button("Portfolio", "https://junaid-ahmed-rupok.github.io/My-World/", width="stretch")
    l4.link_button("Email", "mailto:junaidahmedrupok@gmail.com", width="stretch")

    st.markdown("#### 💼 Work with me")
    st.markdown(
        "Need help with your data? I offer **statistical analysis and ML modelling** for theses, "
        "papers and small businesses — data cleaning, hypothesis testing, regression/ML, and a "
        "clear written report of methods and results. StatsPro does the heavy lifting; I check "
        "the assumptions and explain the findings."
    )
    _hire = licensing.get_setting("HIRE_EMAIL", "junaidahmedrupok@gmail.com")
    st.link_button("✉️ Request a quote",
                   f"mailto:{_hire}?subject=Data%20analysis%20request%20(StatsPro)",
                   width="content")

    st.caption("Found a bug or have a suggestion? Open an issue on the "
               "[StatsPro repository](https://github.com/Junaid-Ahmed-Rupok/statistical-analysis-app/issues).")

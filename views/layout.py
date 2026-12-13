"""Page furniture: CSS, hero banner, tab layout and footer."""
import datetime as _dt
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent


def load_css() -> None:
    css_file = _ROOT / "styles" / "main.css"
    if css_file.exists():
        with open(css_file, encoding="utf-8") as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)


def hero() -> None:
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0A2342 0%,#1B4F72 50%,#0D2F56 100%);
        padding:60px 40px;border-radius:16px;margin-bottom:30px;">
        <h1 style="color:white;font-family:'JetBrains Mono',monospace;font-size:38px;
            font-weight:700;margin:0 0 15px 0;letter-spacing:-1px;">
            Turn Raw Data Into Powerful Insights
        </h1>
        <p style="color:#34D399;font-size:17px;font-weight:300;margin:0 0 30px 0;
            max-width:800px;font-family:'Space Grotesk',sans-serif;">
            Upload any CSV. Get instant EDA, statistical analysis, ML modeling,
            and a professional PDF report — in seconds.
        </p>
        <div style="display:flex;gap:12px;flex-wrap:wrap;">
            <span style="background:rgba(52,211,153,0.12);color:#34D399;padding:7px 18px;
                border-radius:4px;border:1px solid #1a4030;font-weight:600;font-size:12px;
                font-family:'JetBrains Mono',monospace;">Full EDA</span>
            <span style="background:rgba(52,211,153,0.12);color:#34D399;padding:7px 18px;
                border-radius:4px;border:1px solid #1a4030;font-weight:600;font-size:12px;
                font-family:'JetBrains Mono',monospace;">10 Statistical Tests</span>
            <span style="background:rgba(52,211,153,0.12);color:#34D399;padding:7px 18px;
                border-radius:4px;border:1px solid #1a4030;font-weight:600;font-size:12px;
                font-family:'JetBrains Mono',monospace;">15+ Visualizations</span>
            <span style="background:rgba(52,211,153,0.12);color:#34D399;padding:7px 18px;
                border-radius:4px;border:1px solid #1a4030;font-weight:600;font-size:12px;
                font-family:'JetBrains Mono',monospace;">6 ML Models</span>
            <span style="background:rgba(52,211,153,0.12);color:#34D399;padding:7px 18px;
                border-radius:4px;border:1px solid #1a4030;font-weight:600;font-size:12px;
                font-family:'JetBrains Mono',monospace;">PDF + Excel Export</span>
        </div>
    </div>
    """, unsafe_allow_html=True)



def make_tabs() -> list:
    """Create the two-level tabs and return the twelve sections in their original order."""
    _main = st.tabs([
        "📂 Data",
        "🔍 Explore",
        "🧪 Statistics",
        "🤖 ML Studio",
        "📄 Report & About",
    ])
    with _main[0]:
        _t_data = st.tabs(["📂 Upload & Overview", "⚙️ Preprocessing"])
    with _main[1]:
        _t_explore = st.tabs(["📊 EDA", "📈 Visualizations", "💡 AI Insights"])
    with _main[2]:
        _t_stats = st.tabs(["🧪 Statistical Tests", "🩺 Assumption Doctor",
                            "🧑‍🏫 Statistician Review", "✍️ Write-up"])
    with _main[4]:
        _t_report = st.tabs(["📄 PDF Report", "👨‍💻 About"])

    # Each section below keeps its original index; only where it is shown changed.
    tabs = [
        _t_data[0],      # 0 Upload & Overview
        _t_data[1],      # 1 Preprocessing
        _t_explore[0],   # 2 EDA
        _t_stats[0],     # 3 Statistical Tests
        _t_explore[1],   # 4 Visualizations
        _t_explore[2],   # 5 AI Insights
        _t_report[0],    # 6 PDF Report
        _main[3],        # 7 ML Studio
        _t_stats[1],     # 8 Assumption Doctor
        _t_stats[3],     # 9 Write-up
        _t_stats[2],     # 10 Statistician Review
        _t_report[1],    # 11 About
    ]
    return tabs


def footer() -> None:
    st.markdown("---")
    st.markdown(f"""
    <div style="text-align:center;padding:20px;color:#6C757D;font-size:13px;
        font-family:'JetBrains Mono',monospace;">
        Built with ❤️ using Streamlit &nbsp;|&nbsp; StatsPro v2.3 &nbsp;|&nbsp; © {_dt.date.today().year}
    </div>
    """, unsafe_allow_html=True)

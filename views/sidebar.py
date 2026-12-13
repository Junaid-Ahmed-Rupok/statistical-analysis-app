"""The sidebar: how-it-works steps, analysis settings, assistant, Pro licence, privacy."""
from types import SimpleNamespace

import streamlit as st

from modules import licensing, assistant_ui
from views.pro import _activate, _bkash_box, has_pro


def render() -> SimpleNamespace:
    """Draw the sidebar and return the analysis settings chosen there."""
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;padding:20px 0;">
            <h1 style="color:#34D399;font-size:28px;font-family:'JetBrains Mono',monospace;margin:0;">
                📊 StatsPro
            </h1>
            <p style="color:#aaaaaa;font-size:12px;margin-top:6px;font-family:'JetBrains Mono',monospace;">
                Professional Statistical Analysis
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")
        st.markdown("""
        <div style="padding:8px 0;">
            <p style="color:#34D399;font-size:11px;font-family:'JetBrains Mono',monospace;
                text-transform:uppercase;letter-spacing:1.5px;margin-bottom:12px;">
                How It Works
            </p>
            <div style="background:rgba(255,255,255,0.04);padding:12px 14px;border-radius:6px;
                margin:6px 0;border-left:2px solid #2a3a2e;font-family:'JetBrains Mono',monospace;
                font-size:12px;color:#aaaaaa;">
                <strong style="color:#f0f0f0;">1.</strong> Upload your CSV
            </div>
            <div style="background:rgba(255,255,255,0.04);padding:12px 14px;border-radius:6px;
                margin:6px 0;border-left:2px solid #2a3a2e;font-family:'JetBrains Mono',monospace;
                font-size:12px;color:#aaaaaa;">
                <strong style="color:#f0f0f0;">2.</strong> Auto preprocessing
            </div>
            <div style="background:rgba(255,255,255,0.04);padding:12px 14px;border-radius:6px;
                margin:6px 0;border-left:2px solid #2a3a2e;font-family:'JetBrains Mono',monospace;
                font-size:12px;color:#aaaaaa;">
                <strong style="color:#f0f0f0;">3.</strong> Explore &amp; analyze
            </div>
            <div style="background:rgba(255,255,255,0.04);padding:12px 14px;border-radius:6px;
                margin:6px 0;border-left:2px solid #2a3a2e;font-family:'JetBrains Mono',monospace;
                font-size:12px;color:#aaaaaa;">
                <strong style="color:#f0f0f0;">4.</strong> Download PDF + Excel
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")
        with st.expander("⚙️ Analysis Settings", expanded=False):
            correlation_method = st.selectbox("Correlation Method", ["pearson", "spearman"], index=0)
            handle_outliers    = st.checkbox("Handle Outliers", value=True)
        st.markdown("---")
        st.markdown("""
        <div style="text-align:center;padding:8px 0;">
            <div style="color:#777;font-size:11px;margin:5px 0;font-family:'JetBrains Mono',monospace;">
                🔒 Private &amp; Secure
            </div>
            <div style="color:#777;font-size:11px;margin:5px 0;font-family:'JetBrains Mono',monospace;">
                ⚡ Instant Results
            </div>
            <div style="color:#777;font-size:11px;margin:5px 0;font-family:'JetBrains Mono',monospace;">
                🆓 Free to Use
            </div>
        </div>
        """, unsafe_allow_html=True)


    with st.sidebar:
        try:
            assistant_ui.render_button(has_pro(), st.session_state.get("pro_key"),
                                       st.session_state.get("cleaned_df"), st.session_state.get("stats_results"))
        except Exception:
            import traceback; traceback.print_exc()
        if licensing.pro_enabled():
            st.markdown("---")
            if st.session_state.get("pro_active"):
                st.success("💎 Pro active")
                if st.session_state.get("autopay_key"):
                    st.caption("Your licence key. Save it to reactivate later:")
                    st.code(st.session_state.autopay_key, language=None)
            else:
                with st.expander("🔑 Pro license"):
                    key_in = st.text_input("License key", type="password", key="license_key_input")
                    if st.button("Activate", key="license_activate_btn"):
                        try:
                            ok, msg = _activate(key_in)
                            st.session_state.pro_active = ok
                            st.session_state.pro_key = key_in.strip() if ok else None
                            (st.success if ok else st.error)(msg)
                            if ok:
                                st.rerun()
                        except licensing.LicenseError as e:
                            st.warning(str(e))
                    checkout = licensing.get_setting("CHECKOUT_URL")
                    if checkout:
                        st.link_button("Buy Pro", checkout, width="stretch")
                    _bkash_box("sb")
        st.markdown("---")
        with st.expander("🔒 Privacy"):
            st.markdown(
                "- Your file is processed **in memory** for this session only.\n"
                "- StatsPro does **not** save it, write it to a database, or share it.\n"
                "- No tracking or ads.\n"
                "- Closing the tab ends the session.\n"
                "- This demo runs on Streamlit Community Cloud, so your file passes through "
                "their servers while it is processed. For confidential data, run StatsPro on "
                "your own computer (see the README).\n"
                "- Please remove names, phone numbers and IDs before uploading.")
        if st.button("🗑️ Clear my data now", key="clear_data_btn", width="stretch"):
            _keep = {"pro_active", "pro_key", "autopay_key", "autopay_tries", "uploader_n"}
            for _k in list(st.session_state.keys()):
                if _k not in _keep:
                    del st.session_state[_k]
            st.session_state["uploader_n"] = st.session_state.get("uploader_n", 0) + 1
            st.cache_data.clear()
            st.rerun()
        sponsor = licensing.get_setting("SPONSOR_URL")
        if sponsor:
            st.link_button("❤️ Sponsor this project", sponsor, width="stretch")
    return SimpleNamespace(correlation_method=correlation_method, handle_outliers=handle_outliers)

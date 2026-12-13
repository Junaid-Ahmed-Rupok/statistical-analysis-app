"""Pro licence: key checks, the bKash payment box and the upgrade card."""
import streamlit as st

from modules import licensing, autopay


@st.cache_data(ttl=3600, show_spinner=False)
def _check_license(key: str) -> tuple:
    """Cached for an hour so repeat reruns don't hit the licence server.
    Network errors raise (and are therefore not cached)."""
    return licensing.verify_key(
        key,
        store_id=licensing.get_setting("LS_STORE_ID") or None,
        product_id=licensing.get_setting("LS_PRODUCT_ID") or None,
    )


def _activate(key: str) -> tuple:
    """Signed (bKash) keys are checked offline; others go to Lemon Squeezy (cached)."""
    if licensing.is_signed_key(key):
        return licensing.verify_any(key)
    if not licensing.lemon_enabled():
        return False, "That licence key is not valid."
    return _check_license(key)


def _bkash_box(ns: str = "x") -> None:
    """Instructions for paying by bKash. Only shown when bKash is configured."""
    if not licensing.bkash_enabled():
        return
    import urllib.parse as _up
    number  = licensing.get_setting("BKASH_NUMBER")
    plans   = licensing.get_setting("BKASH_PLANS")
    contact = licensing.get_setting("BKASH_CONTACT") or licensing.get_setting("HIRE_EMAIL") or "junaidahmedrupok@gmail.com"
    st.markdown(f"**Pay with bKash**  \n"
                f"1. Send money to **{number}** (Send Money)." + (f"  \n   {plans}" if plans else "") +
                ("  \n2. Enter your bKash **TrxID** below to get your key instantly." if autopay.enabled() else
                 "  \n2. Email your bKash **TrxID** and the email you want the key sent to."
                 "  \n3. You will receive a licence key, usually within a few hours. Paste it here."))
    if autopay.enabled():
        st.markdown("**Already paid? Get your key instantly:**")
        trx_in = st.text_input("bKash TrxID", key=f"autopay_trx_{ns}", placeholder="e.g. 9AB1C2D3EF")
        if st.button("Get my key", key=f"autopay_btn_{ns}", type="primary"):
            import time as _t
            tries = [t for t in st.session_state.get("autopay_tries", []) if _t.time() - t < 600]
            if len(tries) >= 5:
                st.warning("Too many attempts. Please wait a few minutes and try again.")
            else:
                st.session_state.autopay_tries = tries + [_t.time()]
                try:
                    ok, msg, key = autopay.redeem(trx_in)
                except autopay.AutopayError as exc:
                    ok, msg, key = False, str(exc), None
                if ok:
                    st.session_state.autopay_key = key
                    st.session_state.pro_active = True
                    st.session_state.pro_key = key
                    st.rerun()
                else:
                    st.error(msg)
        st.caption("Having trouble? Email your TrxID and we will send a key by hand.")
    subject = _up.quote("StatsPro Pro payment (bKash)")
    body = _up.quote("bKash TrxID: \nAmount: \nPlan (7 days / 30 days): \nMy email: \n")
    b1, b2 = st.columns(2)
    b1.link_button("✉️ Gmail", "https://mail.google.com/mail/?view=cm&fs=1"
                   f"&to={_up.quote(contact)}&su={subject}&body={body}", width="stretch")
    wa = "".join(ch for ch in licensing.get_setting("WHATSAPP_NUMBER") if ch.isdigit())
    if wa:
        wa_text = _up.quote("StatsPro Pro payment. bKash TrxID: ")
        b2.link_button("💬 WhatsApp", f"https://wa.me/{wa}?text={wa_text}", width="stretch")
    st.caption(f"Or email {contact} from any mail app.")


def has_pro() -> bool:
    """Unlocked when licensing is not configured, or a valid key was entered."""
    if not licensing.pro_enabled():
        return True
    if not st.session_state.get("pro_active"):
        return False
    # Re-check signed keys on every run (cheap, offline) so a cancelled or expired key
    # stops working immediately, even for someone who is already using the app.
    key = st.session_state.get("pro_key")
    if key and licensing.is_signed_key(key):
        ok, _ = licensing.verify_any(key)
        if not ok:
            st.session_state.pro_active = False
            st.session_state.pro_key = None
            return False
    return True


def upgrade_card(feature: str) -> None:
    """Shown in place of a Pro-only feature."""
    checkout = licensing.get_setting("CHECKOUT_URL")
    st.markdown(f"""
    <div style="background:#0a1f17;border:1px solid #34D399;border-radius:10px;
        padding:20px;margin:12px 0;font-family:'JetBrains Mono',monospace;">
        <div style="color:#34D399;font-size:15px;font-weight:700;">💎 {feature} is a Pro feature</div>
        <div style="color:#bbb;font-size:13px;margin-top:6px;">
            Pro unlocks: {', '.join(licensing.PRO_FEATURES)}.
            Basic statistics, charts, preprocessing, AI insights and model training stay free.
        </div>
    </div>
    """, unsafe_allow_html=True)
    c1, c2 = st.columns([1, 2])
    if checkout:
        c1.link_button("Get Pro", checkout, width="stretch")
    c2.caption("Already bought it? Enter your key in the sidebar → 🔑 Pro license.")
    if licensing.bkash_enabled():
        with st.expander("🇧🇩 Pay with bKash"):
            _bkash_box("card")

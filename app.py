import streamlit as st
import base64
import hashlib
import numpy as np
import pandas as pd
import re
import math
import string
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CipherAI — Data Encryption Studio",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Syne:wght@400;600;700;800&display=swap');

:root {
    --bg: #0a0c10;
    --surface: #111318;
    --card: #161b22;
    --border: #21262d;
    --accent: #00ff87;
    --accent2: #ff6b6b;
    --accent3: #60a5fa;
    --text: #e6edf3;
    --muted: #7d8590;
    --strong: #ffffff;
}

html, body, [class*="css"], .stApp {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif !important;
}

/* Hide default streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem !important; max-width: 1200px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Hero Header ── */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    letter-spacing: -2px;
    background: linear-gradient(135deg, var(--accent) 0%, var(--accent3) 60%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.hero-sub {
    font-family: 'Space Mono', monospace;
    color: var(--muted);
    font-size: 0.85rem;
    margin-top: 0.5rem;
    letter-spacing: 3px;
    text-transform: uppercase;
}

/* ── Cards ── */
.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}
.card-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ── Result boxes ── */
.result-box {
    background: #0d1117;
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    word-break: break-all;
    color: var(--accent);
    min-height: 60px;
    margin-top: 0.5rem;
}
.result-box.decrypted {
    border-left-color: var(--accent3);
    color: var(--accent3);
}
.result-box.neutral {
    border-left-color: var(--muted);
    color: var(--text);
}

/* ── ML Badge ── */
.badge {
    display: inline-block;
    padding: 0.3rem 0.9rem;
    border-radius: 20px;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-top: 0.5rem;
}
.badge-strong { background: rgba(0,255,135,0.1); color: var(--accent); border: 1px solid var(--accent); }
.badge-medium { background: rgba(96,165,250,0.1); color: var(--accent3); border: 1px solid var(--accent3); }
.badge-weak   { background: rgba(255,107,107,0.1); color: var(--accent2); border: 1px solid var(--accent2); }

/* ── Progress bar custom ── */
.strength-bar-wrap {
    background: var(--border);
    border-radius: 4px;
    height: 6px;
    margin: 0.8rem 0;
    overflow: hidden;
}
.strength-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.4s ease;
}

/* ── Info block ── */
.info-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(255,255,255,0.04);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.3rem 0.7rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: var(--muted);
    margin: 0.2rem;
}

/* ── Streamlit widget overrides ── */
.stTextArea textarea, .stTextInput input {
    background: #0d1117 !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.9rem !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(0,255,135,0.1) !important;
}
.stSelectbox > div > div {
    background: #0d1117 !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
}
.stButton > button {
    background: linear-gradient(135deg, var(--accent), #00cc6a) !important;
    color: #000 !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.8rem !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.6rem 1.5rem !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(0,255,135,0.3) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* Secondary button */
div[data-testid="column"]:nth-child(2) .stButton > button {
    background: rgba(96,165,250,0.1) !important;
    color: var(--accent3) !important;
    border: 1px solid var(--accent3) !important;
    box-shadow: none !important;
}
div[data-testid="column"]:nth-child(2) .stButton > button:hover {
    background: rgba(96,165,250,0.2) !important;
    box-shadow: 0 6px 20px rgba(96,165,250,0.2) !important;
}

/* Slider */
.stSlider > div > div { background: var(--border) !important; }
.stSlider > div > div > div { background: var(--accent) !important; }

/* Radio */
.stRadio label { color: var(--text) !important; }

/* Expander */
.streamlit-expanderHeader {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'Space Mono', monospace !important;
}

/* Divider */
hr { border-color: var(--border) !important; }

/* Metrics */
[data-testid="metric-container"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 1rem !important;
}
[data-testid="metric-container"] label { color: var(--muted) !important; font-family: 'Space Mono', monospace !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color: var(--strong) !important; }

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    border-bottom: 2px solid transparent !important;
    padding: 0.8rem 1.2rem !important;
}
.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
}
.stTabs [data-baseweb="tab-panel"] {
    background: transparent !important;
    padding-top: 1.5rem !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: var(--card) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 10px !important;
    color: var(--muted) !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  ENCRYPTION / DECRYPTION FUNCTIONS
# ─────────────────────────────────────────────

def caesar_encrypt(text: str, shift: int) -> str:
    result = []
    for ch in text:
        if ch.isalpha():
            base = ord('A') if ch.isupper() else ord('a')
            result.append(chr((ord(ch) - base + shift) % 26 + base))
        else:
            result.append(ch)
    return ''.join(result)

def caesar_decrypt(text: str, shift: int) -> str:
    return caesar_encrypt(text, -shift)

def xor_encrypt(text: str, key: str) -> str:
    if not key:
        key = "default"
    key_bytes = key.encode()
    text_bytes = text.encode()
    xored = bytes([b ^ key_bytes[i % len(key_bytes)] for i, b in enumerate(text_bytes)])
    return base64.b64encode(xored).decode()

def xor_decrypt(text: str, key: str) -> str:
    if not key:
        key = "default"
    try:
        key_bytes = key.encode()
        decoded = base64.b64decode(text.encode())
        xored = bytes([b ^ key_bytes[i % len(key_bytes)] for i, b in enumerate(decoded)])
        return xored.decode()
    except Exception:
        return "⚠ Decryption failed — check key or ciphertext."

def base64_encrypt(text: str, key: str = "") -> str:
    combined = (key + text) if key else text
    return base64.b64encode(combined.encode()).decode()

def base64_decrypt(text: str, key: str = "") -> str:
    try:
        decoded = base64.b64decode(text.encode()).decode()
        if key and decoded.startswith(key):
            return decoded[len(key):]
        return decoded
    except Exception:
        return "⚠ Decryption failed — invalid Base64 or wrong key."

def vigenere_encrypt(text: str, key: str) -> str:
    if not key:
        key = "KEY"
    key = key.upper()
    result, k_idx = [], 0
    for ch in text:
        if ch.isalpha():
            shift = ord(key[k_idx % len(key)]) - ord('A')
            base = ord('A') if ch.isupper() else ord('a')
            result.append(chr((ord(ch) - base + shift) % 26 + base))
            k_idx += 1
        else:
            result.append(ch)
    return ''.join(result)

def vigenere_decrypt(text: str, key: str) -> str:
    if not key:
        key = "KEY"
    key = key.upper()
    result, k_idx = [], 0
    for ch in text:
        if ch.isalpha():
            shift = ord(key[k_idx % len(key)]) - ord('A')
            base = ord('A') if ch.isupper() else ord('a')
            result.append(chr((ord(ch) - base - shift) % 26 + base))
            k_idx += 1
        else:
            result.append(ch)
    return ''.join(result)


# ─────────────────────────────────────────────
#  ML — ENCRYPTION / PASSWORD STRENGTH CLASSIFIER
# ─────────────────────────────────────────────

def extract_features(text: str, key: str = "", method: str = "") -> np.ndarray:
    """Extract a rich feature vector from the input."""
    t = text if text else ""
    k = key if key else ""
    length = len(t)
    key_length = len(k)
    unique_chars = len(set(t))
    digit_ratio = sum(c.isdigit() for c in t) / max(length, 1)
    upper_ratio = sum(c.isupper() for c in t) / max(length, 1)
    lower_ratio = sum(c.islower() for c in t) / max(length, 1)
    special_ratio = sum(not c.isalnum() for c in t) / max(length, 1)

    # Entropy
    freq = {}
    for c in t:
        freq[c] = freq.get(c, 0) + 1
    entropy = -sum((v/length) * math.log2(v/length) for v in freq.values()) if length > 0 else 0

    # Key strength features
    k_unique = len(set(k))
    k_has_digits = int(any(c.isdigit() for c in k))
    k_has_special = int(any(not c.isalnum() for c in k))
    k_has_upper = int(any(c.isupper() for c in k))
    k_has_lower = int(any(c.islower() for c in k))

    # Method encoding
    method_map = {"Caesar Cipher": 0.2, "XOR": 0.5, "Base64": 0.3, "Vigenère Cipher": 0.8}
    method_score = method_map.get(method, 0.5)

    return np.array([
        length, key_length, unique_chars, digit_ratio, upper_ratio,
        lower_ratio, special_ratio, entropy, k_unique, k_has_digits,
        k_has_special, k_has_upper, k_has_lower, method_score
    ])

def build_and_train_model():
    """Build a synthetic training dataset and train RandomForest."""
    np.random.seed(42)
    samples = []
    labels = []

    # WEAK examples — short text, no key, weak method
    for _ in range(120):
        length = np.random.randint(2, 8)
        t = ''.join(np.random.choice(list(string.ascii_lowercase), length))
        k = ''.join(np.random.choice(list(string.ascii_lowercase), np.random.randint(0, 4)))
        feats = extract_features(t, k, "Caesar Cipher")
        # inject noise
        feats += np.random.normal(0, 0.05, feats.shape)
        samples.append(feats)
        labels.append(0)  # weak

    # MEDIUM examples
    for _ in range(120):
        length = np.random.randint(8, 20)
        chars = string.ascii_letters + string.digits
        t = ''.join(np.random.choice(list(chars), length))
        k = ''.join(np.random.choice(list(chars), np.random.randint(4, 10)))
        method = np.random.choice(["Base64", "Caesar Cipher"])
        feats = extract_features(t, k, method)
        feats += np.random.normal(0, 0.05, feats.shape)
        samples.append(feats)
        labels.append(1)  # medium

    # STRONG examples
    for _ in range(120):
        length = np.random.randint(12, 40)
        chars = string.ascii_letters + string.digits + string.punctuation
        t = ''.join(np.random.choice(list(chars), length))
        k = ''.join(np.random.choice(list(chars), np.random.randint(8, 20)))
        method = np.random.choice(["XOR", "Vigenère Cipher"])
        feats = extract_features(t, k, method)
        feats += np.random.normal(0, 0.05, feats.shape)
        samples.append(feats)
        labels.append(2)  # strong

    X = np.array(samples)
    y = np.array(labels)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_scaled, y)
    return clf, scaler

@st.cache_resource
def get_model():
    return build_and_train_model()

def predict_strength(text, key, method, clf, scaler):
    feats = extract_features(text, key, method).reshape(1, -1)
    feats_scaled = scaler.transform(feats)
    pred = clf.predict(feats_scaled)[0]
    proba = clf.predict_proba(feats_scaled)[0]
    labels = ["Weak", "Medium", "Strong"]
    return labels[pred], proba

def password_strength_score(password: str) -> tuple[int, list[str]]:
    score = 0
    tips = []
    if len(password) >= 8:  score += 20
    else: tips.append("Use at least 8 characters")
    if len(password) >= 12: score += 10
    if any(c.isupper() for c in password): score += 20
    else: tips.append("Add uppercase letters")
    if any(c.islower() for c in password): score += 20
    else: tips.append("Add lowercase letters")
    if any(c.isdigit() for c in password): score += 15
    else: tips.append("Add numbers")
    if any(not c.isalnum() for c in password): score += 15
    else: tips.append("Add special characters (!@#$...)")
    common = ["password","123456","qwerty","abc123","letmein","monkey","dragon"]
    if password.lower() in common:
        score = 0
        tips = ["This is a commonly used password — change it immediately!"]
    return min(score, 100), tips


# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────
for key in ["encrypted_text","decrypted_text","ml_label","ml_proba","encrypt_done","decrypt_done"]:
    if key not in st.session_state:
        st.session_state[key] = None if "text" in key or "label" in key or "proba" in key else False

clf, scaler = get_model()


# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <p class="hero-title">🔐 CipherAI</p>
  <p class="hero-sub">Data Encryption Studio &mdash; ML-Powered Security Analysis</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="card-title">⚙ Configuration</div>', unsafe_allow_html=True)

    method = st.selectbox(
        "Encryption Method",
        ["Caesar Cipher", "XOR", "Base64", "Vigenère Cipher"],
        help="Algorithm used for encryption/decryption"
    )

    st.markdown("---")

    secret_key = st.text_input(
        "Secret Key",
        type="password",
        placeholder="Enter your secret key…",
        help="Used by XOR, Base64, and Vigenère methods"
    )

    if method == "Caesar Cipher":
        shift = st.slider("Caesar Shift", 1, 25, 13)
    else:
        shift = 13

    st.markdown("---")
    st.markdown('<div class="card-title">ℹ About Methods</div>', unsafe_allow_html=True)
    method_info = {
        "Caesar Cipher": "Classic substitution cipher. Each letter is shifted by a fixed number.",
        "XOR": "XOR each byte of plaintext with the key stream. Fast and key-dependent.",
        "Base64": "Encodes binary data using 64 printable characters. Key adds a prefix.",
        "Vigenère Cipher": "Polyalphabetic cipher using a repeating keyword. Much stronger than Caesar.",
    }
    st.info(method_info[method])

    st.markdown("---")
    st.markdown('<div class="card-title">🤖 ML Model</div>', unsafe_allow_html=True)
    st.caption("Random Forest Classifier trained on 360 synthetic samples across 14 security features.")


# ─────────────────────────────────────────────
#  MAIN TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔒  Encrypt / Decrypt", "🔑  Password Checker", "📁  File Encryption"])


# ══════════════════════════════════════════════
#  TAB 1 — ENCRYPT / DECRYPT
# ══════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 1], gap="large")

    # ── LEFT: INPUT ──────────────────────────
    with col_left:
        st.markdown('<div class="card-title">✏ Input</div>', unsafe_allow_html=True)
        plain_text = st.text_area(
            "Plain Text",
            height=160,
            placeholder="Type or paste your message here…",
            label_visibility="collapsed"
        )

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            encrypt_btn = st.button("🔒 Encrypt", use_container_width=True)
        with col_btn2:
            decrypt_btn = st.button("🔓 Decrypt", use_container_width=True)

        # Encrypt
        if encrypt_btn:
            if not plain_text.strip():
                st.warning("Please enter some text to encrypt.")
            else:
                with st.spinner("Encrypting…"):
                    time.sleep(0.3)
                    if method == "Caesar Cipher":
                        enc = caesar_encrypt(plain_text, shift)
                    elif method == "XOR":
                        enc = xor_encrypt(plain_text, secret_key)
                    elif method == "Base64":
                        enc = base64_encrypt(plain_text, secret_key)
                    else:
                        enc = vigenere_encrypt(plain_text, secret_key)

                    lbl, proba = predict_strength(plain_text, secret_key, method, clf, scaler)
                    st.session_state.encrypted_text = enc
                    st.session_state.ml_label = lbl
                    st.session_state.ml_proba = proba
                    st.session_state.encrypt_done = True
                    st.session_state.decrypt_done = False

        # Decrypt
        if decrypt_btn:
            cipher_input = st.session_state.encrypted_text if st.session_state.encrypted_text else plain_text
            if not cipher_input:
                st.warning("Nothing to decrypt. Encrypt first or paste ciphertext.")
            else:
                with st.spinner("Decrypting…"):
                    time.sleep(0.3)
                    if method == "Caesar Cipher":
                        dec = caesar_decrypt(cipher_input, shift)
                    elif method == "XOR":
                        dec = xor_decrypt(cipher_input, secret_key)
                    elif method == "Base64":
                        dec = base64_decrypt(cipher_input, secret_key)
                    else:
                        dec = vigenere_decrypt(cipher_input, secret_key)
                    st.session_state.decrypted_text = dec
                    st.session_state.decrypt_done = True

    # ── RIGHT: OUTPUT ────────────────────────
    with col_right:
        st.markdown('<div class="card-title">📤 Output</div>', unsafe_allow_html=True)

        # Encrypted
        enc_val = st.session_state.encrypted_text or "—"
        st.markdown(f"""
        <div style="margin-bottom:0.3rem;font-family:'Space Mono',monospace;font-size:0.7rem;letter-spacing:3px;text-transform:uppercase;color:{'#00ff87' if st.session_state.encrypt_done else '#7d8590'}">
            🔒 Encrypted Text
        </div>
        <div class="result-box">{enc_val}</div>
        """, unsafe_allow_html=True)

        if st.session_state.encrypt_done and st.session_state.encrypted_text:
            st.code(st.session_state.encrypted_text, language=None)

        st.markdown("<br>", unsafe_allow_html=True)

        # Decrypted
        dec_val = st.session_state.decrypted_text or "—"
        st.markdown(f"""
        <div style="margin-bottom:0.3rem;font-family:'Space Mono',monospace;font-size:0.7rem;letter-spacing:3px;text-transform:uppercase;color:{'#60a5fa' if st.session_state.decrypt_done else '#7d8590'}">
            🔓 Decrypted Text
        </div>
        <div class="result-box decrypted">{dec_val}</div>
        """, unsafe_allow_html=True)

    # ── ML ANALYSIS SECTION ──────────────────
    if st.session_state.encrypt_done and st.session_state.ml_label:
        st.markdown("---")
        st.markdown('<div class="card-title">🤖 ML Security Analysis</div>', unsafe_allow_html=True)

        lbl = st.session_state.ml_label
        proba = st.session_state.ml_proba

        badge_class = {"Weak": "badge-weak", "Medium": "badge-medium", "Strong": "badge-strong"}[lbl]
        icon = {"Weak": "⚠", "Medium": "⚡", "Strong": "✅"}[lbl]

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Verdict", f"{icon} {lbl}")
        with m2:
            st.metric("Weak Prob", f"{proba[0]*100:.1f}%")
        with m3:
            st.metric("Medium Prob", f"{proba[1]*100:.1f}%")
        with m4:
            st.metric("Strong Prob", f"{proba[2]*100:.1f}%")

        # Visual probability bars
        colors = ["#ff6b6b", "#60a5fa", "#00ff87"]
        names = ["Weak", "Medium", "Strong"]
        st.markdown("<div style='margin-top:1rem'>", unsafe_allow_html=True)
        for name, prob, color in zip(names, proba, colors):
            width_pct = round(prob * 100, 1)
            st.markdown(f"""
            <div style='display:flex;align-items:center;gap:1rem;margin-bottom:0.5rem'>
                <span style='font-family:"Space Mono",monospace;font-size:0.72rem;color:#7d8590;width:60px;text-align:right'>{name}</span>
                <div class='strength-bar-wrap' style='flex:1'>
                    <div class='strength-bar-fill' style='width:{width_pct}%;background:{color}'></div>
                </div>
                <span style='font-family:"Space Mono",monospace;font-size:0.72rem;color:{color};width:40px'>{width_pct}%</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        if lbl == "Weak":
            st.error("🔴 **Low Security Detected** — Use a longer key, add special characters, or switch to XOR / Vigenère cipher.")
        elif lbl == "Medium":
            st.warning("🟡 **Moderate Security** — Consider a stronger key or a more complex encryption method.")
        else:
            st.success("🟢 **Strong Security** — Your encryption configuration looks robust!")


# ══════════════════════════════════════════════
#  TAB 2 — PASSWORD CHECKER
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<div class="card-title">🔑 Password Strength Analyzer</div>', unsafe_allow_html=True)

    pw_col1, pw_col2 = st.columns([1, 1], gap="large")

    with pw_col1:
        password_input = st.text_input(
            "Enter Password",
            type="password",
            placeholder="Type your password to analyze…"
        )
        show_pw = st.checkbox("Show password")
        if show_pw:
            st.code(password_input or "", language=None)

    with pw_col2:
        if password_input:
            score, tips = password_strength_score(password_input)

            if score <= 30:
                color, grade, icon = "#ff6b6b", "Weak", "⚠"
            elif score <= 65:
                color, grade, icon = "#60a5fa", "Moderate", "⚡"
            elif score <= 85:
                color, grade, icon = "#fbbf24", "Strong", "✅"
            else:
                color, grade, icon = "#00ff87", "Very Strong", "🛡"

            st.markdown(f"""
            <div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:0.5rem'>
                <span style='font-family:"Space Mono",monospace;font-size:0.75rem;color:#7d8590;letter-spacing:3px;text-transform:uppercase'>Strength Score</span>
                <span style='font-family:"Syne",sans-serif;font-size:2rem;font-weight:800;color:{color}'>{score}/100</span>
            </div>
            <div class='strength-bar-wrap' style='height:10px'>
                <div class='strength-bar-fill' style='width:{score}%;background:{color}'></div>
            </div>
            <div style='margin-top:0.7rem'>
                <span style='font-family:"Space Mono",monospace;font-size:0.8rem;color:{color}'>{icon} {grade}</span>
            </div>
            """, unsafe_allow_html=True)

            if tips:
                st.markdown("<br>**Suggestions:**", unsafe_allow_html=True)
                for tip in tips:
                    st.markdown(f"<span class='info-chip'>⟶ {tip}</span>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            # Feature breakdown
            st.markdown('<div class="card-title" style="margin-top:1rem">Feature Breakdown</div>', unsafe_allow_html=True)
            checks = {
                "Length ≥ 8": len(password_input) >= 8,
                "Length ≥ 12": len(password_input) >= 12,
                "Uppercase": any(c.isupper() for c in password_input),
                "Lowercase": any(c.islower() for c in password_input),
                "Digits": any(c.isdigit() for c in password_input),
                "Special chars": any(not c.isalnum() for c in password_input),
            }
            check_cols = st.columns(3)
            for i, (label, passed) in enumerate(checks.items()):
                with check_cols[i % 3]:
                    color_dot = "#00ff87" if passed else "#ff6b6b"
                    icon_dot = "✓" if passed else "✗"
                    st.markdown(f"<span style='color:{color_dot};font-family:\"Space Mono\",monospace;font-size:0.8rem'>{icon_dot} {label}</span>", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='text-align:center;padding:3rem;color:#7d8590;font-family:"Space Mono",monospace;font-size:0.85rem'>
                ← Enter a password to analyze its strength
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
#  TAB 3 — FILE ENCRYPTION
# ══════════════════════════════════════════════
with tab3:
    st.markdown('<div class="card-title">📁 File Encryption</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload a text file (.txt)",
        type=["txt"],
        label_visibility="collapsed"
    )

    if uploaded_file:
        file_content = uploaded_file.read().decode("utf-8", errors="replace")
        st.markdown(f"""
        <div class='info-chip'>📄 {uploaded_file.name}</div>
        <div class='info-chip'>📏 {len(file_content):,} chars</div>
        <div class='info-chip'>📦 {uploaded_file.size:,} bytes</div>
        """, unsafe_allow_html=True)

        with st.expander("Preview file content"):
            st.text(file_content[:1000] + ("…" if len(file_content) > 1000 else ""))

        fc1, fc2 = st.columns(2)
        with fc1:
            if st.button("🔒 Encrypt File", use_container_width=True):
                with st.spinner("Encrypting file…"):
                    time.sleep(0.4)
                    if method == "Caesar Cipher":
                        encrypted_content = caesar_encrypt(file_content, shift)
                    elif method == "XOR":
                        encrypted_content = xor_encrypt(file_content, secret_key)
                    elif method == "Base64":
                        encrypted_content = base64_encrypt(file_content, secret_key)
                    else:
                        encrypted_content = vigenere_encrypt(file_content, secret_key)

                    st.success("✅ File encrypted!")
                    st.download_button(
                        "⬇ Download Encrypted File",
                        data=encrypted_content,
                        file_name=f"encrypted_{uploaded_file.name}",
                        mime="text/plain",
                        use_container_width=True
                    )

                    lbl, proba = predict_strength(file_content[:200], secret_key, method, clf, scaler)
                    badge_map = {"Weak": "badge-weak", "Medium": "badge-medium", "Strong": "badge-strong"}
                    st.markdown(f"<br>ML Security: <span class='badge {badge_map[lbl]}'>{lbl}</span>", unsafe_allow_html=True)

        with fc2:
            if st.button("🔓 Decrypt File", use_container_width=True):
                with st.spinner("Decrypting file…"):
                    time.sleep(0.4)
                    if method == "Caesar Cipher":
                        decrypted_content = caesar_decrypt(file_content, shift)
                    elif method == "XOR":
                        decrypted_content = xor_decrypt(file_content, secret_key)
                    elif method == "Base64":
                        decrypted_content = base64_decrypt(file_content, secret_key)
                    else:
                        decrypted_content = vigenere_decrypt(file_content, secret_key)

                    st.success("✅ File decrypted!")
                    st.download_button(
                        "⬇ Download Decrypted File",
                        data=decrypted_content,
                        file_name=f"decrypted_{uploaded_file.name}",
                        mime="text/plain",
                        use_container_width=True
                    )
    else:
        st.markdown("""
        <div style='text-align:center;padding:3rem;color:#7d8590;font-family:"Space Mono",monospace;font-size:0.85rem;border:1px dashed #21262d;border-radius:12px;margin-top:1rem'>
            📁 Upload a .txt file to encrypt or decrypt it
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center;color:#7d8590;font-family:"Space Mono",monospace;font-size:0.7rem;letter-spacing:2px;padding:1rem 0'>
    CIPHERAI &mdash; BUILT WITH STREAMLIT + SCIKIT-LEARN &mdash; EDUCATIONAL PURPOSE ONLY
</div>
""", unsafe_allow_html=True)

"""
AI Sentiment Tracker — Enhanced hybrid version
- offline-first (local transformers on-demand) -> HF Inference API fallback -> heuristic fallback
- sidebar: HF token input + validate button (no hardcoded tokens)
- defensive: works if optional libs missing
"""

from datetime import datetime
import os
import sqlite3
import hashlib
import secrets
import io
import traceback
import json

import streamlit as st
import pandas as pd
import requests

# optional libs
try:
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except Exception:
    PLOTLY_AVAILABLE = False

try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except Exception:
    FPDF_AVAILABLE = False

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

try:
    from huggingface_hub import InferenceClient
    HF_HUB_AVAILABLE = True
except Exception:
    HF_HUB_AVAILABLE = False

# ---------------------------
# paths & storage
# ---------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "sentiment_log.csv")
DB_PATH = os.path.join(DATA_DIR, "users_and_data.db")

# ---------------------------
# sqlite init
# ---------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sentiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            username TEXT,
            text TEXT,
            label TEXT,
            score REAL
        )
    """)
    conn.commit()
    return conn

DB_CONN = init_db()

# load csv if present
if os.path.exists(CSV_PATH):
    try:
        df = pd.read_csv(CSV_PATH)
    except Exception:
        df = pd.DataFrame(columns=["timestamp", "username", "text", "label", "score"])
else:
    df = pd.DataFrame(columns=["timestamp", "username", "text", "label", "score"])

# ---------------------------
# security helpers
# ---------------------------
def hash_password(password: str, salt: bytes = None):
    if salt is None:
        salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120000)
    return dk.hex(), salt.hex()

def verify_password(password: str, stored_hash_hex: str, salt_hex: str):
    salt = bytes.fromhex(salt_hex)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120000).hex()
    return secrets.compare_digest(dk, stored_hash_hex)

# ---------------------------
# NEW: Fast sentiment analyzer
# ---------------------------
def fast_sentiment(text):
    """Quick rule-based sentiment analysis"""
    text = text.lower()
    pos = ["good", "great", "happy", "love", "excellent", "nice", "wonderful", 
           "amazing", "awesome", "fantastic", "joy", "pleasant", "positive", "success"]
    neg = ["bad", "sad", "angry", "hate", "terrible", "worse", "poor",
           "horrible", "awful", "nasty", "worst", "negative", "fail"]
    
    score = 0
    for p in pos:
        if p in text:
            score += 1
    for n in neg:
        if n in text:
            score -= 1
    
    if score > 0:
        return "POSITIVE", min(0.5 + score * 0.1, 0.99)
    elif score < 0:
        return "NEGATIVE", min(0.5 + abs(score) * 0.1, 0.99)
    return "NEUTRAL", 0.5

# ---------------------------
# NEW: Simplified HF API sentiment
# ---------------------------
def hf_api_sentiment(text, api_key, model_name="distilbert/distilbert-base-uncased-finetuned-sst-2-english"):
    """HF Inference API call - correct method with provider specification"""
    
    # Method 1: Try huggingface_hub InferenceClient with provider (recommended)
    if HF_HUB_AVAILABLE:
        try:
            # CRITICAL: Must specify provider="hf-inference" for serverless inference
            client = InferenceClient(provider="hf-inference", api_key=api_key)
            result = client.text_classification(text, model=model_name)
            
            # Result format: [{"label": "POSITIVE", "score": 0.999}, ...]
            if isinstance(result, list) and len(result) > 0:
                # Get the top prediction
                top_result = max(result, key=lambda x: x.get("score", 0))
                label = top_result.get("label", "UNKNOWN")
                score = top_result.get("score", 0.5)
                return label, float(score)
        except Exception as e:
            st.warning(f"InferenceClient failed: {str(e)}")
    
    # Fallback to fast sentiment if hub not available or fails
    st.warning("Falling back to fast sentiment")
    return fast_sentiment(text)

# ---------------------------
# heuristic sentiment + simple emotion mapping
# ---------------------------
POS_WORDS = set("""good great amazing awesome excellent fantastic happy joy love like pleasant positive success wonderful superb best yay""".split())
NEG_WORDS = set("""bad terrible horrible awful sad hate dislike angry nasty poor worst negative fail frustration""".split())
ANGER_WORDS = set("angry furious rage annoyed irritated mad".split())
SAD_WORDS = set("sad sorrow depressed unhappy grief".split())
JOY_WORDS = set("happy joy ecstatic delighted".split())
FEAR_WORDS = set("fear scared afraid terrified anxious".split())

def heuristic_sentiment_and_emotion(text):
    t = (text or "").lower()
    pos = sum(1 for w in POS_WORDS if w in t)
    neg = sum(1 for w in NEG_WORDS if w in t)
    if pos == neg:
        label = "NEUTRAL"
        score = 0.5
    elif pos > neg:
        label = "POSITIVE"
        score = min(0.6 + 0.15 * (pos - neg), 0.99)
    else:
        label = "NEGATIVE"
        score = min(0.6 + 0.15 * (neg - pos), 0.99)

    if any(w in t for w in ANGER_WORDS):
        emotion = "anger"
    elif any(w in t for w in SAD_WORDS):
        emotion = "sadness"
    elif any(w in t for w in JOY_WORDS):
        emotion = "joy"
    elif any(w in t for w in FEAR_WORDS):
        emotion = "fear"
    else:
        emotion = "joy" if label == "POSITIVE" else ("sadness" if label == "NEGATIVE" else "neutral")
    return label, float(score), emotion

# ---------------------------
# local transformers loader (cached)
# ---------------------------
@st.cache_resource(show_spinner=False)
def load_transformer_pipeline(model_name="distilbert-base-uncased-finetuned-sst-2-english", device=-1):
    """
    returns (pipeline, None) or (None, error_message)
    """
    if not TRANSFORMERS_AVAILABLE:
        return None, "transformers library not installed"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        nlp = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, device=device)
        return nlp, None
    except Exception as e:
        return None, f"failed to load local model: {e}\n{traceback.format_exc()}"

# ---------------------------
# persistence helpers
# ---------------------------
def save_result(username, text, label, score):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # sqlite
    try:
        cur = DB_CONN.cursor()
        cur.execute("INSERT INTO sentiments (timestamp, username, text, label, score) VALUES (?, ?, ?, ?, ?)",
                    (ts, username, text, label, score))
        DB_CONN.commit()
    except Exception:
        pass
    # csv
    global df
    new_row = {"timestamp": ts, "username": username, "text": text, "label": label, "score": score}
    try:
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    except Exception:
        try:
            df.loc[len(df)] = new_row
        except Exception:
            pass
    try:
        df.to_csv(CSV_PATH, index=False)
    except Exception:
        pass

# ---------------------------
# PDF export helper
# ---------------------------
def create_pdf_report(dataframe: pd.DataFrame):
    """Return (bytes, mime, filename)"""
    if FPDF_AVAILABLE:
        try:
            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=12)
            pdf.add_page()
            pdf.set_font("Arial", "B", 14)
            pdf.cell(0, 8, "AI Sentiment Tracker - Report", ln=True, align="C")
            pdf.ln(4)
            pdf.set_font("Arial", size=10)
            total = len(dataframe)
            pos = dataframe['label'].astype(str).str.contains('POSITIVE', na=False).sum()
            neg = dataframe['label'].astype(str).str.contains('NEGATIVE', na=False).sum()
            neut = dataframe['label'].astype(str).str.contains('NEUTRAL', case=False, na=False).sum()
            pdf.cell(0, 7, f"total records: {total} | positive: {pos} | negative: {neg} | neutral: {neut}", ln=True)
            pdf.ln(6)
            pdf.set_font("Arial", size=9)
            cols = ["timestamp", "username", "label", "score", "text"]
            rows = dataframe[cols].head(40).values.tolist()
            pdf.set_fill_color(240, 240, 240)
            pdf.cell(35, 7, "timestamp", 1, 0, 'C', fill=True)
            pdf.cell(30, 7, "user", 1, 0, 'C', fill=True)
            pdf.cell(25, 7, "label", 1, 0, 'C', fill=True)
            pdf.cell(18, 7, "score", 1, 0, 'C', fill=True)
            pdf.cell(0, 7, "text", 1, 1, 'C', fill=True)
            for r in rows:
                ts, user, label, score, text = r[0], r[1], r[2], r[3], r[4]
                ts = (ts or "")[:19]
                user = (user or "")[:18]
                label = (label or "")[:12]
                score_str = ""
                try:
                    score_str = f"{float(score):.2f}"
                except Exception:
                    score_str = ""
                text_short = (text or "").replace("\n", " ")[:80]
                pdf.cell(35, 6, ts, 1, 0)
                pdf.cell(30, 6, user, 1, 0)
                pdf.cell(25, 6, label, 1, 0)
                pdf.cell(18, 6, score_str, 1, 0)
                pdf.cell(0, 6, text_short, 1, 1)
            out_str = pdf.output(dest='S')
            if isinstance(out_str, str):
                out_bytes = out_str.encode('latin-1')
            else:
                out_bytes = out_str
            return out_bytes, "application/pdf", "report.pdf"
        except Exception:
            pass
    # fallback to csv bytes
    buf = io.BytesIO()
    try:
        dataframe.to_csv(buf, index=False)
        buf.seek(0)
        return buf.read(), "text/csv", "report.csv"
    except Exception:
        return b"", "application/octet-stream", "empty.bin"

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="AI Sentiment Tracker", layout="wide", page_icon="🧠")

# background image
BACKGROUND_IMAGE = "https://images.unsplash.com/photo-1504384308090-c894fdcc538d?auto=format&fit=crop&w=1920&q=80"

st.markdown(
    f"""
    <style>
    .stApp {{
      background-image: url('{BACKGROUND_IMAGE}');
      background-size: cover;
      background-attachment: fixed;
      background-position: center;
      color: #eaeaff;
    }}
    .panel {{
      background: rgba(0,0,0,0.55);
      padding: 1.2rem;
      border-radius: 12px;
      box-shadow: 0 8px 30px rgba(0,0,0,0.45);
    }}
    .stButton>button {{
      background: linear-gradient(90deg,#6a5cff,#9a7bff);
      color: white; font-weight:600; border: none; padding: .5rem 1rem;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🧠 AI Sentiment Tracker (Enhanced Hybrid)")

# top controls
c1, c2, c3 = st.columns([3,1,1])
with c1:
    st.markdown("**offline-first hybrid** — local model → HF API → fast heuristic")
with c2:
    premium_ui = st.checkbox("premium ui", value=False)
with c3:
    fast_mode = st.checkbox("force fastest", value=False)

# premium styling
if premium_ui:
    st.markdown("""
    <style>
      .stApp { background: linear-gradient(180deg,#06061a,#0b0b2a); }
    </style>
    """, unsafe_allow_html=True)

# Sidebar: auth & model controls
st.sidebar.header("Account & Model")
auth_action = st.sidebar.radio("Account", ["Login", "Register", "Guest"], index=0)
if "user" not in st.session_state:
    st.session_state["user"] = None
current_user = None

# auth UI
if auth_action == "Register":
    st.sidebar.subheader("Create Account")
    new_user = st.sidebar.text_input("Username", key="reg_user")
    new_pass = st.sidebar.text_input("Password", type="password", key="reg_pass")
    if st.sidebar.button("Create Account"):
        if not new_user or not new_pass:
            st.sidebar.error("Provide username & password")
        else:
            cur = DB_CONN.cursor()
            cur.execute("SELECT 1 FROM users WHERE username = ?", (new_user,))
            if cur.fetchone():
                st.sidebar.error("Username exists")
            else:
                ph, salt = hash_password(new_pass)
                cur.execute("INSERT INTO users (username, password_hash, salt, created_at) VALUES (?,?,?,?)",
                            (new_user, ph, salt, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
                DB_CONN.commit()
                st.sidebar.success("Account created — please login")
elif auth_action == "Login":
    st.sidebar.subheader("Login")
    user_input = st.sidebar.text_input("Username", key="login_user")
    pass_input = st.sidebar.text_input("Password", type="password", key="login_pass")
    if st.sidebar.button("Login"):
        cur = DB_CONN.cursor()
        cur.execute("SELECT password_hash, salt FROM users WHERE username = ?", (user_input,))
        row = cur.fetchone()
        if not row:
            st.sidebar.error("Invalid username")
        else:
            stored_hash, salt = row
            if verify_password(pass_input, stored_hash, salt):
                st.sidebar.success("Logged in")
                st.session_state["user"] = user_input
                current_user = user_input
            else:
                st.sidebar.error("Invalid password")
else:
    if st.sidebar.button("Continue as Guest"):
        st.session_state["user"] = "guest"
        current_user = "guest"

if st.session_state.get("user") and not current_user:
    current_user = st.session_state.get("user")
if not current_user:
    current_user = "guest"

st.sidebar.markdown("---")
st.sidebar.subheader("Analysis Method")

analysis_method = st.sidebar.radio(
    "Choose analysis method:",
    ["Auto (Hybrid)", "Fast Heuristic", "HF API", "Local Transformers"],
    index=0
)

# Model selection for transformers
model_name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
if analysis_method == "Local Transformers":
    model_name = st.sidebar.selectbox("Model", 
        ["distilbert/distilbert-base-uncased-finetuned-sst-2-english",
         "cardiffnlp/twitter-roberta-base-sentiment",
         "nlptown/bert-base-multilingual-uncased-sentiment"], 
        index=0)
    load_model_now = st.sidebar.button("Load Local Model Now")

# HF token input
hf_token = ""
if analysis_method in ["HF API", "Auto (Hybrid)"]:
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Hugging Face API Token**")
    
    if not HF_HUB_AVAILABLE:
        st.sidebar.warning("⚠️ Install huggingface_hub: `pip install huggingface_hub`")
    
    hf_token = st.sidebar.text_input(
        "HF Token (hf_...)", 
        value=os.environ.get("HF_API_TOKEN", ""), 
        type="password", 
        key="hf_token_input"
    )
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("Save"):
            if hf_token:
                os.environ["HF_API_TOKEN"] = hf_token
                st.sidebar.success("✓ Saved")
            else:
                st.sidebar.warning("No token")
    
    with col2:
        if st.button("Validate"):
            effective = hf_token or os.environ.get("HF_API_TOKEN")
            if not effective:
                st.sidebar.error("No token")
            else:
                try:
                    lab, sc = hf_api_sentiment("I am happy", effective, "distilbert/distilbert-base-uncased-finetuned-sst-2-english")
                    st.sidebar.success(f"✓ Valid: {lab}")
                except Exception as e:
                    st.sidebar.error("Invalid token")

emotion_mode = st.sidebar.checkbox("Show emotion", value=False)

# ---------------------------
# main UI: panel
# ---------------------------
st.markdown("<div class='panel'>", unsafe_allow_html=True)
st.subheader("Enter Text to Analyze")
text = st.text_area("Your text", height=140, placeholder="Type or paste text here...")

col1, col2, col3 = st.columns([1,1,1])
with col2:
    analyze = st.button("🔍 Analyze Sentiment", use_container_width=True)

if analyze:
    if not text.strip():
        st.warning("Please enter some text to analyze")
    else:
        with st.spinner("Analyzing sentiment..."):
            label = None
            score = 0.0
            emotion = None
            used = "unknown"

            # Fast mode override
            if fast_mode or analysis_method == "Fast Heuristic":
                label, score = fast_sentiment(text)
                if emotion_mode:
                    _, _, emotion = heuristic_sentiment_and_emotion(text)
                used = "fast_heuristic"
            
            # HF API method
            elif analysis_method == "HF API":
                effective_token = hf_token or os.environ.get("HF_API_TOKEN")
                if not effective_token:
                    st.error("HF API token required")
                    label, score = fast_sentiment(text)
                    used = "fast_heuristic (no token)"
                else:
                    label, score = hf_api_sentiment(text, effective_token, model_name)
                    used = "hf_api"
                if emotion_mode:
                    _, _, emotion = heuristic_sentiment_and_emotion(text)
            
            # Local Transformers
            elif analysis_method == "Local Transformers":
                nlp_pipeline, model_error = load_transformer_pipeline(model_name)
                if nlp_pipeline is None:
                    st.error(f"Failed to load model: {model_error}")
                    label, score = fast_sentiment(text)
                    used = "fast_heuristic (model failed)"
                else:
                    try:
                        raw = nlp_pipeline(text)
                        if isinstance(raw, list) and raw:
                            label = raw[0].get("label")
                            score = float(raw[0].get("score", 0.0))
                        used = "local_transformers"
                    except Exception as e:
                        st.error(f"Model error: {e}")
                        label, score = fast_sentiment(text)
                        used = "fast_heuristic (runtime error)"
                if emotion_mode:
                    _, _, emotion = heuristic_sentiment_and_emotion(text)
            
            # Auto (Hybrid) - try in order
            else:
                # Try local transformers first
                nlp_pipeline, model_error = load_transformer_pipeline(model_name)
                if nlp_pipeline is not None:
                    try:
                        raw = nlp_pipeline(text)
                        if isinstance(raw, list) and raw:
                            label = raw[0].get("label")
                            score = float(raw[0].get("score", 0.0))
                        used = "local_transformers"
                    except Exception:
                        pass
                
                # Fallback to HF API
                if label is None:
                    effective_token = hf_token or os.environ.get("HF_API_TOKEN")
                    if effective_token:
                        try:
                            label, score = hf_api_sentiment(text, effective_token, model_name)
                            used = "hf_api"
                        except Exception:
                            pass
                
                # Final fallback to fast sentiment
                if label is None:
                    label, score = fast_sentiment(text)
                    used = "fast_heuristic"
                
                if emotion_mode:
                    _, _, emotion = heuristic_sentiment_and_emotion(text)

        # Display results
        st.markdown("---")
        st.markdown("### 📊 Analysis Results")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            sentiment_color = {"POSITIVE": "🟢", "NEGATIVE": "🔴", "NEUTRAL": "⚪"}.get(label.upper(), "⚪")
            st.metric("Sentiment", f"{sentiment_color} {label}")
        with col2:
            st.metric("Confidence", f"{score:.2%}")
        with col3:
            st.metric("Method", used.replace("_", " ").title())
        
        if emotion_mode and emotion:
            st.markdown(f"**Detected Emotion:** {emotion.title()} ")

        # Save result
        username = current_user or "guest"
        save_result(username, text, label, score)
        st.success("✓ Result saved to history")

st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------
# analytics
# ---------------------------
st.markdown("---")
st.subheader("📈 Analytics Dashboard")

# reload df from csv or sqlite
try:
    df = pd.read_csv(CSV_PATH)
except Exception:
    try:
        df = pd.read_sql_query("SELECT timestamp, username, text, label, score FROM sentiments", DB_CONN)
    except Exception:
        df = pd.DataFrame(columns=["timestamp","username","text","label","score"])

if df.empty:
    st.info("📭 No data yet — submit some texts to populate analytics")
else:
    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    except Exception:
        pass

    # Stats row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Analyses", len(df))
    with col2:
        pos_count = df["label"].astype(str).str.contains("POSITIVE", na=False).sum()
        st.metric("Positive", pos_count)
    with col3:
        neg_count = df["label"].astype(str).str.contains("NEGATIVE", na=False).sum()
        st.metric("Negative", neg_count)
    with col4:
        neut_count = df["label"].astype(str).str.contains("NEUTRAL", case=False, na=False).sum()
        st.metric("Neutral", neut_count)

    # distribution
    try:
        counts = df["label"].astype(str).value_counts().reset_index()
        counts.columns = ["label", "count"]
        if PLOTLY_AVAILABLE:
            fig = px.bar(counts, x="label", y="count", color="label", 
                        title="Sentiment Distribution",
                        color_discrete_map={"POSITIVE": "#4ade80", "NEGATIVE": "#f87171", "NEUTRAL": "#94a3b8"})
            fig.update_layout(template="plotly_white" if premium_ui else "plotly_dark", title_x=0.5)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.dataframe(counts)
    except Exception:
        st.info("Could not render distribution chart")

    # timeline
    if "timestamp" in df.columns:
        try:
            df_sorted = df.sort_values("timestamp")
            if PLOTLY_AVAILABLE:
                fig2 = px.line(df_sorted, x="timestamp", y="score", color="label", 
                              title="Sentiment Confidence Over Time")
                fig2.update_layout(template="plotly_white" if premium_ui else "plotly_dark", title_x=0.5)
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.line_chart(df_sorted.set_index("timestamp")["score"])
        except Exception:
            st.info("Could not render timeline")

    with st.expander("📋 View Full History"):
        try:
            st.dataframe(df.sort_values("timestamp", ascending=False), use_container_width=True)
        except Exception:
            st.dataframe(df, use_container_width=True)

# ---------------------------
# export / backup
# ---------------------------
st.markdown("---")
st.subheader("💾 Export & Backup")
col1, col2 = st.columns(2)
with col1:
    if st.button("📄 Download PDF Report", use_container_width=True):
        data_for_report = df.copy()
        if data_for_report.empty:
            st.info("No data to export")
        else:
            try:
                bytes_out, mime, fname = create_pdf_report(data_for_report)
                if bytes_out:
                    st.download_button("⬇️ Download", data=bytes_out, file_name=fname, mime=mime)
                else:
                    st.error("Failed to create export")
            except Exception as e:
                st.error("Export failed")
                st.exception(e)

with col2:
    if st.button("📊 Download CSV", use_container_width=True):
        if df.empty:
            st.info("No data to export")
        else:
            csv = df.to_csv(index=False)
            st.download_button("⬇️ Download CSV", data=csv, file_name="sentiment_data.csv", mime="text/csv")

# ---------------------------
# admin clear
# ---------------------------
st.markdown("---")
if st.checkbox("⚠️ Admin: Clear All Data"):
    st.warning("This will permanently delete all sentiment records!")
    if st.button("🗑️ Confirm Clear Data", type="primary"):
        try:
            cur = DB_CONN.cursor()
            cur.execute("DELETE FROM sentiments")
            DB_CONN.commit()
            if os.path.exists(CSV_PATH):
                os.remove(CSV_PATH)
            df = pd.DataFrame(columns=["timestamp","username","text","label","score"])
            st.success("✓ All data cleared")
            st.rerun()
        except Exception as e:
            st.error("Failed to clear data")
            st.exception(e)

st.markdown("---")
st.markdown("© 2025 AI Sentiment Tracker — Enhanced Hybrid System")
"""
Multilingual Speech Emotion Recognition - Streamlit app (English / Hindi / Marathi)
Pick a language, or use Auto-detect. All model logic is in ser_engine.py.
"""
import os, io, hashlib, tempfile, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
import ser_engine as eng
warnings.filterwarnings("ignore")

st.set_page_config(page_title="SER · English · Hindi · Marathi", page_icon="🎙️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
*, html, body, [class*="css"]{ font-family:'Space Grotesk',sans-serif; }

.stApp { background: #F0F2F5; }
[data-testid="stSidebar"]{ background:#FFFFFF; border-right:2px solid #D1D5DB; }
[data-testid="stSidebar"] *{ color:#1a1a1a !important; }

/* ── Header ── */
.ser-header{
  background:linear-gradient(135deg,#1A3A6E 0%,#2563EB 100%);
  border:none; border-radius:14px; padding:28px 36px;
  margin-bottom:24px; position:relative; overflow:hidden;
}
.ser-header h1{
  font-size:2.2rem; font-weight:700; margin:0 0 6px 0;
  color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important;
}
.ser-header p{ color:#BFDBFE; font-size:.95rem; margin:0; }

/* ── Metric cards ── */
.metric-card{
  background:#FFFFFF;
  border:2px solid #1A3A6E; border-radius:12px;
  padding:20px; text-align:center;
  box-shadow:0 2px 8px rgba(0,0,0,0.08);
}
.mc-label{ font-size:.7rem; text-transform:uppercase; letter-spacing:.14em;
           color:#6B7280; margin-bottom:10px; font-weight:600; }
.mc-value{ font-size:1.8rem; font-weight:700; color:#1A3A6E;
           font-family:'JetBrains Mono',monospace; }
.mc-sub{ font-size:.73rem; color:#6B7280; margin-top:6px; }

/* ── Result card ── */
.result-card{
  background:#FFFFFF;
  border-radius:14px; padding:28px 32px; margin:16px 0;
  border:2px solid #1A3A6E;
  box-shadow:0 4px 16px rgba(0,0,0,0.10);
}
.emotion-title{
  font-size:3rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase;
}
.confidence-num{
  font-size:2.4rem; font-weight:700; font-family:'JetBrains Mono',monospace;
}

/* ── Probability bar ── */
.prob-row{ display:flex; align-items:center; gap:12px; margin:6px 0; }
.prob-label{ width:90px; font-size:.85rem; color:#1a1a1a; font-weight:600; }
.prob-track{ flex:1; background:#E5E7EB; border-radius:6px;
             height:14px; overflow:hidden; border:1px solid #D1D5DB; }
.prob-fill{ height:100%; border-radius:5px; }
.prob-pct{ width:58px; text-align:right; font-family:'JetBrains Mono',monospace;
           font-size:.85rem; color:#1a1a1a; font-weight:700; }
.prob-arrow{ width:16px; font-size:.9rem; font-weight:700; }

/* ── Transcript ── */
.transcript-box{
  background:#EFF6FF; border:1px solid #93C5FD;
  border-left:4px solid #1A3A6E; border-radius:10px;
  padding:16px 20px; font-family:'JetBrains Mono',monospace;
  font-size:.88rem; color:#1a1a1a; margin:16px 0; line-height:1.8;
}
.transcript-warn{
  background:#FFF7ED; border-left-color:#EA580C;
  border-color:#FED7AA; color:#7C2D12;
}

/* ── Section title ── */
.sec-title{
  font-size:.74rem; font-weight:700; text-transform:uppercase;
  letter-spacing:.15em; color:#1A3A6E; margin:24px 0 12px 0;
  padding-bottom:6px; border-bottom:2px solid #1A3A6E;
}

/* ── NLP badges ── */
.badge-ok{
  display:inline-block; padding:5px 16px; border-radius:20px; font-size:.75rem;
  font-weight:600; background:#DCFCE7; border:1.5px solid #16A34A; color:#15803D;
}
.badge-skip{
  display:inline-block; padding:5px 16px; border-radius:20px; font-size:.75rem;
  font-weight:600; background:#FEF3C7; border:1.5px solid #D97706; color:#92400E;
}

/* ── Contribution metric row ── */
.contrib-row{
  display:flex; justify-content:space-between; align-items:center;
  padding:8px 12px; border-radius:8px; margin:4px 0;
  background:#F8F9FA; border:1px solid #E5E7EB;
}
.contrib-label{ font-size:.82rem; color:#374151; font-weight:500; }
.contrib-value{ font-family:'JetBrains Mono',monospace; font-size:.88rem;
                font-weight:700; color:#1A3A6E; }

/* ── Upload / mic box ── */
.drop-box{
  background:#FFFFFF; border:2px dashed #9CA3AF; border-radius:14px;
  padding:32px 20px; text-align:center; margin:12px 0;
  transition:.2s;
}
.drop-box:hover{ border-color:#1A3A6E; }
.drop-hint{ font-size:.82rem; color:#6B7280; margin-top:8px; }
[data-testid="stFileUploader"]{
  border:2px dashed #9CA3AF !important;
  border-radius:14px !important; background:#FFFFFF !important;
}
[data-testid="stFileUploader"]:hover{ border-color:#1A3A6E !important; }

/* ── Buttons ── */
.stButton > button{
  background:#1A3A6E !important;
  color:#FFFFFF !important; border:2px solid #1A3A6E !important;
  border-radius:10px !important; font-weight:600 !important;
  letter-spacing:.04em !important; padding:10px 32px !important;
}
.stButton > button:hover{
  background:#1E40AF !important;
  border-color:#1E40AF !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"]{
  background:#F3F4F6 !important; border-radius:10px !important;
  border:1px solid #E5E7EB !important; gap:4px !important;
}
.stTabs [data-baseweb="tab"]{ color:#374151 !important; font-weight:500 !important; }
.stTabs [aria-selected="true"]{
  color:#1A3A6E !important; font-weight:700 !important;
  border-bottom:2px solid #1A3A6E !important;
}

/* ── Misc ── */
h1,h2,h3,h4,h5{ color:#1A3A6E !important; }
p,li,span{ color:#1a1a1a; }
label{ color:#374151 !important; font-weight:500 !important; }
code{ background:#F3F4F6 !important; color:#1A3A6E !important; border-radius:4px; }
hr{ border-color:#E5E7EB !important; }
audio{ width:100%; border-radius:8px; border:1px solid #E5E7EB; }
.stAlert{ border-radius:10px !important; }
.stProgress > div > div{ background:#1A3A6E !important; }

/* ── Force LIGHT theme everywhere (even if browser / Streamlit is set to dark) ── */
:root{ color-scheme: light; }
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"]{ background:#F0F2F5 !important; color:#1a1a1a; }
[data-testid="stHeader"]{ background:#F0F2F5 !important; }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div{ background:#FFFFFF !important; }
input, textarea, [data-baseweb="input"], [data-baseweb="base-input"]{
  background:#FFFFFF !important; color:#1a1a1a !important; }
[data-testid="stExpander"]{ background:#FFFFFF !important; border:1px solid #D1D5DB !important; border-radius:10px !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *{ color:#1A3A6E !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *{ color:#4B5563 !important; }
[data-testid="stFileUploaderDropzone"]{ background:#FFFFFF !important; }
[data-testid="stFileUploaderDropzone"] *{ color:#374151 !important; }

/* Button label must stay white on the navy button (global p/span colour would override it) */
.stButton > button, .stButton > button *,
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] .stButton > button *{ color:#FFFFFF !important; }

/* ── Branch contribution cards (NLP · CNN · Fusion) ── */
.branch-grid{ display:flex; gap:8px; flex-wrap:nowrap; margin:4px 0 10px 0; }
.branch-card{
  flex:1 1 0; min-width:0; background:#FFFFFF; border-radius:12px;
  padding:12px 10px 10px 10px; border:2px solid #D1D5DB;
  box-shadow:0 2px 8px rgba(0,0,0,0.06);
}
.branch-card.nlp{ border-color:#7B1FA2; }
.branch-card.cnn{ border-color:#2563EB; }
.branch-card.fus{ border-color:#15803D; }
.bc-head{ font-size:.66rem; text-transform:uppercase; letter-spacing:.1em;
          font-weight:800; margin-bottom:12px; white-space:nowrap; }
.branch-card.nlp .bc-head{ color:#7B1FA2; }
.branch-card.cnn .bc-head{ color:#1D4ED8; }
.branch-card.fus .bc-head{ color:#15803D; }
.bc-key{ font-size:.68rem; color:#6B7280; margin-bottom:2px; font-weight:600; }
.bc-val{ font-size:.98rem; font-weight:700; margin-bottom:10px;
         font-family:'JetBrains Mono',monospace; word-break:break-word; }
.bc-note{ font-size:.68rem; color:#B45309; line-height:1.3; }
.lang-chip{display:inline-block;padding:5px 16px;border-radius:20px;font-size:.78rem;font-weight:700;
  background:#EFF6FF;border:1.5px solid #1A3A6E;color:#1A3A6E;margin-right:8px;}
.det-box{background:#FFFFFF;border:1px solid #93C5FD;border-left:4px solid #2563EB;border-radius:10px;
  padding:12px 18px;margin:10px 0;font-size:.88rem;color:#1a1a1a;}
[data-testid="stRadio"] label p{color:#1a1a1a !important;}
</style>
""", unsafe_allow_html=True)

PALETTE = {"angry": "#ff6b6b", "happy": "#ffd93d", "neutral": "#6bcb77", "sad": "#4d96ff",
           "surprise": "#c77dff", "fear": "#ff9a3c", "disgust": "#00b4d8", "calm": "#f72585"}
EMOJIS = {"angry": "😠", "happy": "😊", "neutral": "😐", "sad": "😢",
          "surprise": "😲", "fear": "😨", "disgust": "🤢", "calm": "😌"}
TEXT_PALETTE = {"angry": "#DC2626", "happy": "#B45309", "neutral": "#15803D", "sad": "#1D4ED8",
                "surprise": "#7E22CE", "fear": "#C2410C", "disgust": "#0E7490", "calm": "#BE185D"}
em_text = lambda l: TEXT_PALETTE.get(str(l).lower(), "#374151")
em_color = lambda l: PALETTE.get(str(l).lower(), "#888888")
em_emoji = lambda l: EMOJIS.get(str(l).lower(), "🎯")
SUPPORTED = ["wav", "mp3", "mp4", "m4a", "flac", "ogg", "webm"]
MODES = {"🌐 Auto-detect": "auto", "English": "en", "हिन्दी (Hindi)": "hi", "मराठी (Marathi)": "mr"}


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


# ---------------------------------------------------------------- sidebar
cfg = eng.load_cfg()
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")
    st.markdown("##### Model folders")
    cfg["en"]["dir"] = st.text_input("English folder", cfg["en"]["dir"])
    cfg["hi"]["audio_dir"] = st.text_input("Hindi audio folder", cfg["hi"]["audio_dir"])
    cfg["hi"]["nlp_dir"] = st.text_input("Hindi NLP folder", cfg["hi"]["nlp_dir"])
    cfg["mr"]["audio_dir"] = st.text_input("Marathi audio folder", cfg["mr"]["audio_dir"])
    cfg["mr"]["nlp_dir"] = st.text_input("Marathi NLP folder", cfg["mr"]["nlp_dir"])
    cfg["whisper_mr"] = st.selectbox("Marathi Whisper size", ["auto", "small", "medium", "large-v3"],
                                     index=0, help="auto = large-v3 on GPU, small on CPU")
    cfg["lid_model"] = st.selectbox("Language-detection Whisper", ["base", "small", "tiny"], index=0)
    st.markdown("##### Model files found")
    for lg in eng.LANGS:
        ok_f, miss = eng.check_language(lg, cfg)
        st.markdown(f"{'✅' if ok_f else '❌'} {eng.LANG_NAMES[lg]}")
        if not ok_f:
            with st.expander(f"missing for {lg}"):
                st.code("\n".join(miss))
    st.markdown("---")
    st.markdown("##### Fusion weight")
    use_default_w = st.checkbox("Use each language's default", value=True,
                                help="English: saved alpha (0.70 if missing) · Hindi: 0.70 · Marathi: 0.50")
    aw_user = st.slider("Audio branch weight", 0.0, 1.0, 0.70, 0.05, disabled=use_default_w)
    aw = None if use_default_w else aw_user
    st.caption("Applies only when the text branch is reliable. If not, audio gets 100%.")
    st.markdown("---")
    if st.button("🔄  Clear loaded models", use_container_width=True):
        eng.clear_cache()
        st.session_state.pop("det", None)
        st.success("Cleared. Models load again on the next analysis.")

st.markdown("""
<div class="ser-header">
  <h1>🎙️ Speech Emotion Recognition</h1>
  <p>English · Hindi · Marathi · audio model + Whisper transcript model, late fusion · choose the language or let it auto-detect</p>
</div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- language selector
st.markdown('<div class="sec-title">Language</div>', unsafe_allow_html=True)
mode_label = st.radio("Language of the audio", list(MODES), horizontal=True,
                      label_visibility="collapsed", key="mode")
mode = MODES[mode_label]
if mode == "auto":
    st.caption("Auto mode: Whisper listens to the clip first and picks English, Hindi or Marathi. "
               "You can press **Detect language** to see the guess before analysing.")
else:
    st.caption(f"Manual mode: {eng.LANG_NAMES[mode]} models will be used. Detection is skipped.")


# ---------------------------------------------------------------- info cards
_show = [mode] if mode != "auto" else list(eng.LANGS)
_cols = st.columns(len(eng.LANGS))
_info = {"en": ("CNN 262-D + TF-IDF LR", "Whisper base.en"),
         "hi": ("RBF-SVM 524-D + TF-IDF SVC", "Whisper base"),
         "mr": ("CNN 262-D + transformer", "Whisper large-v3 (small on CPU)")}
for _c, _lg in zip(_cols, eng.LANGS):
    _ok = eng.check_language(_lg, cfg)[0]
    _sel = _lg in _show
    _c.markdown(f"""<div class="metric-card" style="{'' if _sel else 'opacity:.55;'}">
      <div class="mc-label">{eng.LANG_NAMES[_lg]}</div>
      <div class="mc-value" style="font-size:1.1rem;">{'files found' if _ok else 'files missing'}</div>
      <div class="mc-sub">{_info[_lg][0]}<br>{_info[_lg][1]}</div></div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- results
def show_results(R):
    em, cf, text, ok, aw_ = R["final_emotion"], R["confidence"], R["text"], R["nlp_reliable"], R["audio_weight"]
    ec, ect, ee, mt, classes = em_color(em), em_text(em), em_emoji(em), R["metrics"], R["classes"]
    A, N = R["audio_name"], R["nlp_name"]

    det = R.get("detection")
    chips = f'<span class="lang-chip">🌍 {esc(R["language_name"])}</span>'
    chips += f'<span class="lang-chip">{"auto-detected" if R["lang_mode"] == "auto" else "chosen by you"}</span>'
    st.markdown(f'<div style="margin:6px 0 0 0;">{chips}</div>', unsafe_allow_html=True)
    if det:
        pr = " · ".join(f"{eng.LANG_NAMES[l].split(' ')[0]} {p*100:.0f}%" for l, p in det["probs"].items())
        st.markdown(f'<div class="det-box">🔎 Language scores: {pr}'
                    f'{"<br>" + esc(det["note"]) if det["note"] else ""}</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="result-card">
      <div style="display:flex;align-items:center;gap:28px;flex-wrap:wrap;">
        <div style="font-size:5rem;line-height:1;filter:drop-shadow(0 0 20px {ec});">{ee}</div>
        <div>
          <div class="emotion-title" style="color:{ect};">{esc(em.upper())}</div>
          <div class="confidence-num" style="color:{ect};">{cf:.1f}%
            <span style="font-size:1rem;color:#6B7280;font-family:'Space Grotesk';"> confidence</span></div>
          <div style="margin-top:10px;display:flex;gap:10px;flex-wrap:wrap;">
            {"<span class='badge-ok'>✅ Text branch active</span>" if ok else "<span class='badge-skip'>⚠️ Audio-only mode</span>"}
            <span style="font-size:.76rem;color:#6B7280;padding:5px 0;">weights: {aw_:.0%} audio · {1-aw_:.0%} text</span>
          </div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

    col_p, col_m = st.columns([3, 2])
    with col_p:
        st.markdown('<div class="sec-title">Fusion Probabilities</div>', unsafe_allow_html=True)
        for c in classes:
            v, col = R["fusion_probs"][c] * 100, em_color(c)
            arr = "◀" if c == em else ""
            glow = f"box-shadow:0 0 8px {col};" if c == em else ""
            st.markdown(
                f'<div class="prob-row"><span class="prob-label"><b>{esc(c)}</b></span>'
                f'<div class="prob-track"><div class="prob-fill" style="width:{v:.1f}%;background:{col};{glow}"></div></div>'
                f'<span class="prob-pct">{v:.1f}%</span><span class="prob-arrow" style="color:#1A3A6E;">{arr}</span></div>',
                unsafe_allow_html=True)
    with col_m:
        st.markdown(f'<div class="sec-title">Text · Audio · Fusion Contribution</div>', unsafe_allow_html=True)

        def card(css, title, emoji, pred, conf, note=""):
            if pred is None:
                p_html = '<div class="bc-val" style="color:#B45309;">SKIPPED</div>'
                c_html = '<div class="bc-val" style="color:#9CA3AF;">—</div>'
            else:
                col = em_text(pred)
                p_html = f'<div class="bc-val" style="color:{col};">{esc(pred.upper())}</div>'
                c_html = f'<div class="bc-val" style="color:{col};">{conf:.1f}%</div>'
            n_html = f'<div class="bc-note">{esc(note)}</div>' if note else ""
            return (f'<div class="branch-card {css}"><div class="bc-head">{emoji} {esc(title)}</div>'
                    f'<div class="bc-key">Prediction</div>{p_html}<div class="bc-key">Confidence</div>{c_html}{n_html}</div>')
        st.markdown('<div class="branch-grid">'
                    + card("nlp", "Text", "🗣️", mt["nlp_prediction"] if ok else None, mt["nlp_confidence"],
                           "" if ok else R["nlp_reason"])
                    + card("cnn", A, "🎵", mt["audio_prediction"], mt["audio_confidence"])
                    + card("fus", "Fusion", "⚡", mt["fusion_prediction"], mt["fusion_confidence"])
                    + '</div>', unsafe_allow_html=True)
        if mt["audio_nlp_agree"] is None:
            ag, agc = "N/A (text skipped)", "#6B7280"
        else:
            ag = "Yes" if mt["audio_nlp_agree"] else "No"
            agc = "#15803D" if mt["audio_nlp_agree"] else "#B45309"
        rows = [(f"Conf. Delta (Fusion − {A})", f"{mt['confidence_delta']:+.2f}%",
                 "#15803D" if mt["confidence_delta"] >= 0 else "#B91C1C"),
                ("Audio ↔ Text Agree", ag, agc),
                ("Text Informativeness", f"{mt['nlp_informativeness']:.1f}%",
                 "#15803D" if mt["nlp_informativeness"] > 30 else "#B45309"),
                ("Text on Pred.", f"{mt['nlp_on_pred']:.1f}%", "#7B1FA2"),
                ("Text Status", "Active" if ok else "Skipped", "#15803D" if ok else "#B91C1C")]
        for label, val, color in rows:
            st.markdown(f'<div class="contrib-row"><span class="contrib-label">{esc(label)}</span>'
                        f'<span class="contrib-value" style="color:{color};">{esc(val)}</span></div>',
                        unsafe_allow_html=True)

    st.markdown(f'<div class="sec-title">Whisper Transcript ({esc(R["whisper_model"])})</div>', unsafe_allow_html=True)
    if ok:
        st.markdown(f'<div class="transcript-box">💬 {esc(text)}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="transcript-box transcript-warn">⚠️ Text branch skipped — {esc(R["nlp_reason"])}<br>'
                    f'<span style="opacity:.7">Raw: {esc(text) or "(empty)"}</span></div>', unsafe_allow_html=True)
    for w in R.get("warnings", []):
        st.warning(w)

    st.markdown('<div class="sec-title">Branch Comparison Chart</div>', unsafe_allow_html=True)
    colors = [em_color(c) for c in classes]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(f"{R['language_name'].split(' ')[0]}  ·  Detected: {em.upper()}  ·  {cf:.1f}%  ·  "
                 f"{'text active' if ok else 'audio-only'}", fontsize=13, fontweight="bold", color="#1A3A6E", y=1.04)
    panels = [([R["nlp_probs"][c] * 100 for c in classes], f"Text ({N})" if ok else "Text — SKIPPED",
               colors if ok else ["#BBBBBB"] * len(classes)),
              ([R["audio_probs"][c] * 100 for c in classes], f"Audio ({R['audio_desc']})", colors),
              ([R["fusion_probs"][c] * 100 for c in classes], f"Fusion ({aw_:.0%} audio · {1-aw_:.0%} text)", colors)]
    for ax, (vals, title, bc) in zip(axes, panels):
        ew = [2.5 if c == em else 0 for c in classes]
        el = ["#111111" if c == em else "none" for c in classes]
        bars = ax.bar(classes, vals, color=bc, edgecolor=el, linewidth=ew, width=0.58)
        ax.set_facecolor("#FFFFFF"); ax.set_ylim(0, 115)
        ax.set_ylabel("Probability (%)", fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold", color="#1A3A6E", pad=10)
        ax.tick_params(axis="x", rotation=30, labelsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", alpha=0.3, color="#CCCCCC"); ax.set_axisbelow(True)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{v:.1f}%", ha="center",
                    fontsize=9, color="#1A1A1A", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    with st.expander("📊 Raw probability data"):
        r2 = lambda d: {k: round(v * 100, 2) for k, v in d.items()}
        st.json({"language": R["language"], "language_mode": R["lang_mode"],
                 "detection": ({k: (round(v, 4) if isinstance(v, float) else v) for k, v in det.items()
                                if k != "probs"} | {"probs": r2(det["probs"])}) if det else None,
                 "final_emotion": em, "confidence_pct": round(cf, 2), "text_reliable": ok,
                 "text_reason": R["nlp_reason"], "no_speech_prob": round(R["no_speech_prob"], 3),
                 "effective_audio_weight": aw_, "gate": R["gate_desc"], "metrics": mt,
                 "text_probs": r2(R["nlp_probs"]), "audio_probs": r2(R["audio_probs"]),
                 "fusion_probs": r2(R["fusion_probs"]), "transcript": text})


# ---------------------------------------------------------------- audio input
st.markdown('<div class="sec-title">Input Audio</div>', unsafe_allow_html=True)
t_up, t_mic = st.tabs(["📁  Upload File", "🎤  Record Microphone"])
src_bytes, src_name = None, None
with t_up:
    upl = st.file_uploader("Drop audio here", type=SUPPORTED, label_visibility="collapsed")
    if upl is not None:
        src_bytes, src_name = upl.getvalue(), upl.name
    else:
        st.markdown("""<div class="drop-box"><div style="font-size:2.8rem;">📂</div>
          <p style="color:#374151;margin:8px 0;font-weight:500;">Drag & drop or click to browse</p>
          <p class="drop-hint">WAV · MP3 · MP4 · M4A · FLAC · OGG</p></div>""", unsafe_allow_html=True)
with t_mic:
    try:
        from audiorecorder import audiorecorder
        seg = audiorecorder("⏺  Start Recording", "⏹  Stop Recording", "", key="mic")
        if len(seg) > 0 and src_bytes is None:
            buf = io.BytesIO(); seg.export(buf, format="wav")
            src_bytes, src_name = buf.getvalue(), "recording.wav"
        if len(seg) > 0:
            st.caption(f"🎙️ {len(seg)/1000:.1f}s recorded" +
                       ("" if upl is None else " (an uploaded file is selected and will be used instead)"))
    except ImportError:
        st.info("Microphone needs `streamlit-audiorecorder` (uploads work without it).")


def save_tmp(data, name):
    h = hashlib.md5(data).hexdigest()
    cur = st.session_state.get("tmp")
    if cur and cur["h"] == h and os.path.exists(cur["p"]):
        return cur["p"], h
    if cur and os.path.exists(cur["p"]):
        try: os.unlink(cur["p"])
        except OSError: pass
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ".wav"
    fd, p = tempfile.mkstemp(suffix=ext); os.close(fd)
    with open(p, "wb") as f:
        f.write(data)
    st.session_state["tmp"] = {"h": h, "p": p}
    st.session_state.pop("det", None) if st.session_state.get("det", {}).get("h") != h else None
    return p, h


if src_bytes:
    path, fh = save_tmp(src_bytes, src_name)
    st.audio(src_bytes)
    st.caption(f"📁 {src_name} · {len(src_bytes)/1024:.1f} KB")

    b1, b2, _ = st.columns([1.3, 1.3, 4])
    detect_clicked = b1.button("🌐  Detect language", key="btn_det")
    run_clicked = b2.button("🔍  Analyse Emotion", key="btn_run")

    if detect_clicked:
        with st.spinner("Detecting language ..."):
            try:
                d = eng.auto_language(eng.ensure_wav(path), cfg)
                st.session_state["det"] = {"h": fh, "d": d}
            except Exception as e:
                st.error(f"Language detection failed: {e}")
    sd = st.session_state.get("det")
    if sd and sd["h"] == fh:
        d = sd["d"]
        pr = " · ".join(f"{eng.LANG_NAMES[l].split(' ')[0]} {p*100:.0f}%" for l, p in d["probs"].items())
        st.markdown(f'<div class="det-box">🔎 Detected: <b>{esc(eng.LANG_NAMES[d["lang"]])}</b> '
                    f'({d["confidence"]*100:.0f}%) · {pr}{"<br>" + esc(d["note"]) if d["note"] else ""}</div>',
                    unsafe_allow_html=True)
        if mode != "auto" and d["lang"] != mode:
            st.warning(f"You chose {eng.LANG_NAMES[mode]} but the clip sounds like {eng.LANG_NAMES[d['lang']]}. "
                       "Your choice will be used.")

    if run_clicked:
        pb = st.progress(0, text="Starting ...")
        try:
            pre = sd["d"] if (mode == "auto" and sd and sd["h"] == fh) else None
            R = eng.analyse(path, lang=mode, cfg=cfg, aw=aw, detected=pre,
                            progress=lambda v, t: pb.progress(int(v), text=t))
            st.session_state["res"] = {"h": fh, "R": R}
        except Exception as e:
            pb.empty(); st.error(f"Error: {e}"); st.stop()
        pb.empty()
    # keep the last result on screen when other widgets are touched
    sr_ = st.session_state.get("res")
    if sr_ and sr_["h"] == fh:
        st.markdown('<div class="sec-title">Analysis Results</div>', unsafe_allow_html=True)
        show_results(sr_["R"])
else:
    st.caption("Add an audio file or a recording, then press **Analyse Emotion**.")

st.markdown("---")
st.markdown('<p style="text-align:center;font-size:.78rem;color:#1e3050;">English · Hindi · Marathi · '
            'audio model + Whisper transcript model · late fusion with a text-reliability gate</p>',
            unsafe_allow_html=True)

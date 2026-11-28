"""
Seniors Dataset — Multimodal SER Streamlit App (Fixed + Enhanced UI)
Root-cause fix: case-insensitive NLP->CNN label mapping
"""
import os, re, subprocess, warnings, pickle, tempfile, json
import numpy as np, librosa, joblib
import matplotlib, matplotlib.pyplot as plt
matplotlib.use("Agg")
import streamlit as st
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
warnings.filterwarnings("ignore")

st.set_page_config(page_title="SER · Seniors", page_icon="🎙️",
                   layout="wide", initial_sidebar_state="expanded")

# ─── CSS ──────────────────────────────────────────────────────────────────────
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
</style>
""", unsafe_allow_html=True)

# ─── CONSTANTS ────────────────────────────────────────────────────────────────
PALETTE = {
    "angry":"#ff6b6b","happy":"#ffd93d","neutral":"#6bcb77",
    "sad":"#4d96ff","surprise":"#c77dff","fear":"#ff9a3c",
    "disgust":"#00b4d8","calm":"#f72585",
}
EMOJIS = {
    "angry":"😠","happy":"😊","neutral":"😐","sad":"😢",
    "surprise":"😲","fear":"😨","disgust":"🤢","calm":"😌",
}
NLP_NORMALISE = {
    "happiness":"happy","sadness":"sad","anger":"angry","fearful":"fear",
    "disgust":"disgust","neutral":"neutral","surprised":"surprise","calm":"calm",
}

# Darker shades of the same hues — used for TEXT on the light background
# (bars / charts keep the brighter PALETTE colours)
TEXT_PALETTE = {
    "angry":"#DC2626","happy":"#B45309","neutral":"#15803D","sad":"#1D4ED8",
    "surprise":"#7E22CE","fear":"#C2410C","disgust":"#0E7490","calm":"#BE185D",
}
def em_text(label):  return TEXT_PALETTE.get(str(label).lower(), "#374151")
def em_color(label): return PALETTE.get(str(label).lower(), "#888888")
def em_emoji(label): return EMOJIS.get(str(label).lower(), "🎯")

SR=22050; N_MFCC=40; HOP=512; FFT=2048; DUR=3; OFF=0.5
MAX_TOK=128; MIN_WORDS=3; UNIFORM_THR=0.08
SUPPORTED = ["wav","mp3","mp4","m4a","flac","ogg","webm"]

# ─── MODEL LOADER ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_models(model_dir):
    from tensorflow.keras.models import load_model as kl

    cnn   = kl(f"{model_dir}/final_model.keras", compile=False)
    with open(f"{model_dir}/final_scaler.pkl","rb") as f: sc=pickle.load(f)
    with open(f"{model_dir}/label_encoder.pkl","rb") as f: cle=pickle.load(f)

    bp = f"{model_dir}/nlp_distilbert"
    if not os.path.exists(f"{bp}/config.json"):
        raise FileNotFoundError(f"DistilBERT not found at {bp}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = DistilBertTokenizerFast.from_pretrained(bp)
    nlp = DistilBertForSequenceClassification.from_pretrained(bp)
    nlp = nlp.to(dev).eval()
    nle = joblib.load(f"{model_dir}/nlp_label_encoder.pkl")

    # THE FIX: case-insensitive mapping
    cc  = list(cle.classes_)
    ccl = [c.lower() for c in cc]
    nc  = list(nle.classes_)

    def _res(name):
        n = name.lower()
        if n in ccl: return ccl.index(n)
        norm = NLP_NORMALISE.get(n, n)
        if norm in ccl: return ccl.index(norm)
        return None

    mapping = {i:_res(c) for i,c in enumerate(nc) if _res(c) is not None}

    cnn_acc=nlp_acc=None
    for fname,key,store in [("metadata.json","final_test_accuracy","ca"),
                             ("nlp_metadata.json","test_acc","na")]:
        try:
            with open(f"{model_dir}/{fname}") as f:
                v=json.load(f).get(key)
            if store=="ca": cnn_acc=v
            else: nlp_acc=v
        except: pass

    return dict(cnn=cnn,sc=sc,cle=cle,cc=cc,ccl=ccl,
                tok=tok,nlp=nlp,dev=dev,nle=nle,nc=nc,
                mapping=mapping,cnn_acc=cnn_acc,nlp_acc=nlp_acc)

@st.cache_resource(show_spinner=False)
def load_whisper():
    import whisper; return whisper.load_model("small")

# ─── HELPERS ──────────────────────────────────────────────────────────────────
def ensure_wav(path):
    if path.rsplit(".",1)[-1].lower()=="wav": return path
    dst=path.rsplit(".",1)[0]+"_c.wav"
    subprocess.call(f"ffmpeg -y -i '{path}' -ar 22050 -ac 1 '{dst}'",
                    shell=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    return dst if os.path.exists(dst) else (_ for _ in ()).throw(RuntimeError("ffmpeg failed"))

def audio_feats(wav,sc):
    d,sr=librosa.load(wav,duration=DUR,offset=OFF)
    mfcc=librosa.feature.mfcc(y=d,sr=sr,n_mfcc=N_MFCC,hop_length=HOP,n_fft=FFT)
    stft=np.abs(librosa.stft(d,n_fft=FFT,hop_length=HOP))
    feat=np.hstack([
        np.mean(mfcc.T,0), np.mean(librosa.feature.delta(mfcc).T,0),
        np.mean(librosa.feature.delta(mfcc,order=2).T,0),
        np.mean(librosa.feature.chroma_stft(S=stft,sr=sr).T,0),
        np.mean(librosa.feature.melspectrogram(y=d,sr=sr,hop_length=HOP,n_fft=FFT).T,0),
        [float(np.mean(librosa.feature.zero_crossing_rate(d,hop_length=HOP)))],
        [float(np.mean(librosa.feature.rms(y=d,hop_length=HOP)))],
    ])
    return sc.transform(feat.reshape(1,-1)).reshape(1,-1,1).astype(np.float32)

def nlp_probs(text, M):
    n  = len(M["cc"])
    cln= re.sub(r"\s+"," ",re.sub(r"[^a-zA-Z\s'\-]","",
                re.sub(r"\[.*?\]","",text.lower()))).strip()
    words=[w for w in re.sub(r"[^a-z\s]","",cln).split() if len(w)>2]
    if len(words)<MIN_WORDS:
        return np.ones((1,n))/n, False, "transcript too short"
    enc=M["tok"](cln,max_length=MAX_TOK,padding="max_length",
                 truncation=True,return_tensors="pt")
    with torch.no_grad():
        lgt=M["nlp"](input_ids=enc["input_ids"].to(M["dev"]),
                     attention_mask=enc["attention_mask"].to(M["dev"])).logits
    np_=torch.softmax(lgt,dim=1).cpu().numpy()[0]
    al =np.zeros((1,n),dtype=np.float32)
    for ni,ci in M["mapping"].items(): al[0,ci]+=np_[ni]
    s  =al.sum()
    if s==0:
        return np.ones((1,n))/n, False, "no class mapping matched"
    al /= s
    if float(np.max(al)) < 1/n+UNIFORM_THR:
        return np.ones((1,n))/n, False, f"near-uniform (max={np.max(al):.3f})"
    return al, True, "ok"

def run_inference(audio_path, M, wm, aw, pb=None):
    wav = ensure_wav(audio_path)
    if pb: pb.progress(10, text="Transcribing (Whisper small) ...")

    res  = wm.transcribe(wav,fp16=False,condition_on_previous_text=False)
    text = res["text"].strip()
    segs = res.get("segments",[])
    nosp = float(np.mean([s.get("no_speech_prob",0) for s in segs])) if segs else 0.0
    if pb: pb.progress(40, text="Running DistilBERT NLP ...")

    nl,ok,reason = nlp_probs(text, M)
    if nosp>=0.6: ok=False; reason=f"high no_speech_prob ({nosp:.3f})"
    eaw = aw if ok else 1.0
    etw = 1.0-eaw
    if pb: pb.progress(68, text="Running CNN audio ..." if ok else "NLP skipped → CNN only ...")

    ap = M["cnn"].predict(audio_feats(wav,M["sc"]),verbose=0)
    if pb: pb.progress(90, text="Fusing ...")

    fp  = eaw*ap + etw*nl
    idx = int(np.argmax(fp))
    em  = M["cc"][idx]
    cf  = float(fp[0,idx])*100
    if pb: pb.progress(100, text="Done!")

    # Contribution metrics
    n       = len(M["cc"])
    cnn_idx = int(np.argmax(ap))
    cnn_em  = M["cc"][cnn_idx]
    cnn_cf  = float(ap[0,cnn_idx])*100
    nlp_idx = int(np.argmax(nl))                     # NLP branch's own top class
    nlp_em  = M["cc"][nlp_idx]
    nlp_cf  = float(nl[0,nlp_idx])*100
    nlp_ent = -np.sum(nl[0]*np.log(nl[0]+1e-9))
    info    = (1-nlp_ent/np.log(n))*100

    return {
        "text":text,"final_emotion":em,"confidence":cf,
        "nlp_reliable":ok,"nlp_reason":reason,"no_speech_prob":nosp,
        "audio_weight":eaw,
        "nlp_probs":  {c:float(nl[0,i])  for i,c in enumerate(M["cc"])},
        "audio_probs":{c:float(ap[0,i])  for i,c in enumerate(M["cc"])},
        "fusion_probs":{c:float(fp[0,i]) for i,c in enumerate(M["cc"])},
        "metrics":{
            "nlp_prediction":nlp_em,"nlp_confidence":round(nlp_cf,2),
            "cnn_prediction":cnn_em,"cnn_confidence":round(cnn_cf,2),
            "fusion_prediction":em,"fusion_confidence":round(cf,2),
            "confidence_delta":round(cf-cnn_cf,2),
            "cnn_nlp_agree":(nlp_em==cnn_em) if ok else None,
            "nlp_informativeness":round(info,1),
            "nlp_on_pred":round(float(nl[0,idx])*100,1),
            "nlp_reliable":ok,
        }
    }

# ─── RESULT DISPLAY ───────────────────────────────────────────────────────────
def show_results(R, M):
    em   = R["final_emotion"]
    cf   = R["confidence"]
    text = R["text"]
    ok   = R["nlp_reliable"]
    aw   = R["audio_weight"]
    ec   = em_color(em)          # bright hue  → bars / glow
    ect  = em_text(em)           # darker hue  → text on light background
    ee   = em_emoji(em)
    mt   = R["metrics"]

    # ── Top result card ───────────────────────────────────────────────────
    st.markdown(f"""
    <div class="result-card">
      <div style="display:flex;align-items:center;gap:28px;flex-wrap:wrap;">
        <div style="font-size:5rem;line-height:1;filter:drop-shadow(0 0 20px {ec});">{ee}</div>
        <div>
          <div class="emotion-title" style="color:{ect};">{em.upper()}</div>
          <div class="confidence-num" style="color:{ect};">{cf:.1f}%
            <span style="font-size:1rem;color:#6B7280;font-family:'Space Grotesk';"> confidence</span>
          </div>
          <div style="margin-top:10px;display:flex;gap:10px;flex-wrap:wrap;">
            {"<span class='badge-ok'>✅ NLP active</span>" if ok else "<span class='badge-skip'>⚠️ CNN-only mode</span>"}
            <span style="font-size:.76rem;color:#6B7280;padding:5px 0;">
              weights: {aw:.0%} audio · {1-aw:.0%} text
            </span>
          </div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

    col_probs, col_metrics = st.columns([3,2])

    # ── Probability bars ──────────────────────────────────────────────────
    with col_probs:
        st.markdown('<div class="sec-title">Fusion Probabilities</div>', unsafe_allow_html=True)
        for c in M["cc"]:
            v   = R["fusion_probs"][c]*100
            col = em_color(c)
            arr = "◀" if c==em else ""
            st.markdown(
                f'<div class="prob-row">'
                f'<span class="prob-label"><b>{c}</b></span>'
                f'<div class="prob-track">'
                f'<div class="prob-fill" style="width:{v:.1f}%;background:{col};'
                f'{"box-shadow:0 0 8px "+col+";" if c==em else ""}"></div>'
                f'</div>'
                f'<span class="prob-pct">{v:.1f}%</span>'
                f'<span class="prob-arrow" style="color:#1A3A6E;">{arr}</span>'
                f'</div>',
                unsafe_allow_html=True)

    # ── Branch contribution panel: NLP · CNN · Fusion (three separate columns) ──
    with col_metrics:
        st.markdown('<div class="sec-title">NLP · CNN · Fusion Contribution</div>',
                    unsafe_allow_html=True)

        def branch_card(css, title, emoji, pred, conf, note=""):
            """One column of the panel: branch name, predicted emotion, confidence."""
            if pred is None:                                   # branch skipped
                pred_html = '<div class="bc-val" style="color:#B45309;">SKIPPED</div>'
                conf_html = '<div class="bc-val" style="color:#9CA3AF;">—</div>'
            else:
                col = em_text(pred)
                pred_html = f'<div class="bc-val" style="color:{col};">{pred.upper()}</div>'
                conf_html = f'<div class="bc-val" style="color:{col};">{conf:.1f}%</div>'
            note_html = f'<div class="bc-note">{note}</div>' if note else ""
            return (f'<div class="branch-card {css}">'
                    f'<div class="bc-head">{emoji} {title}</div>'
                    f'<div class="bc-key">Prediction</div>{pred_html}'
                    f'<div class="bc-key">Confidence</div>{conf_html}'
                    f'{note_html}</div>')

        nlp_note = "" if ok else R["nlp_reason"]
        st.markdown(
            '<div class="branch-grid">'
            + branch_card("nlp", "NLP",    "🗣️",
                          mt["nlp_prediction"] if ok else None, mt["nlp_confidence"], nlp_note)
            + branch_card("cnn", "CNN",    "🎵", mt["cnn_prediction"],    mt["cnn_confidence"])
            + branch_card("fus", "Fusion", "⚡", mt["fusion_prediction"], mt["fusion_confidence"])
            + '</div>', unsafe_allow_html=True)

        delta_c = "#15803D" if mt["confidence_delta"]>=0 else "#B91C1C"
        if mt["cnn_nlp_agree"] is None:
            agree_txt, agree_c = "N/A (NLP skipped)", "#6B7280"
        else:
            agree_txt = "Yes" if mt["cnn_nlp_agree"] else "No"
            agree_c   = "#15803D" if mt["cnn_nlp_agree"] else "#B45309"
        info_c  = "#15803D" if mt["nlp_informativeness"]>30 else "#B45309"
        ok_c    = "#15803D" if ok else "#B91C1C"

        rows = [
            ("Conf. Delta (Fusion − CNN)", f"{mt['confidence_delta']:+.2f}%", delta_c),
            ("CNN ↔ NLP Agree",            agree_txt,                         agree_c),
            ("NLP Informativeness",        f"{mt['nlp_informativeness']:.1f}%", info_c),
            ("NLP on Pred.",               f"{mt['nlp_on_pred']:.1f}%",        "#7B1FA2"),
            ("NLP Status",                 "Active" if ok else "Skipped",      ok_c),
        ]
        for label, val, color in rows:
            st.markdown(
                f'<div class="contrib-row">'
                f'<span class="contrib-label">{label}</span>'
                f'<span class="contrib-value" style="color:{color};">{val}</span>'
                f'</div>', unsafe_allow_html=True)

    # ── Transcript ────────────────────────────────────────────────────────
    st.markdown('<div class="sec-title">Whisper Transcript</div>', unsafe_allow_html=True)
    if ok:
        st.markdown(f'<div class="transcript-box">💬 {text}</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div class="transcript-box transcript-warn">'
            f'⚠️ NLP skipped — {R["nlp_reason"]}<br>'
            f'<span style="opacity:.7">Raw: {text or "(empty)"}</span></div>',
            unsafe_allow_html=True)

    # ── Branch comparison chart ───────────────────────────────────────────
    st.markdown('<div class="sec-title">Branch Comparison Chart</div>', unsafe_allow_html=True)

    classes  = M["cc"]
    nlp_v    = [R["nlp_probs"][c]*100  for c in classes]
    audio_v  = [R["audio_probs"][c]*100 for c in classes]
    fuse_v   = [R["fusion_probs"][c]*100 for c in classes]
    # FIXED: use em_color() which does .lower() lookup
    colors   = [em_color(c) for c in classes]

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        f"Detected: {em.upper()}  ·  {cf:.1f}% confidence  ·  {'NLP active' if ok else 'CNN-only mode'}",
        fontsize=13, fontweight="bold", color="#1A3A6E", y=1.04)

    nlp_tc = "#1A3A6E" if ok else "#B45309"
    panels = [
        (nlp_v,   "NLP  (DistilBERT)" if ok else "NLP  — SKIPPED", nlp_tc,   colors if ok else ["#BBBBBB"]*len(classes)),
        (audio_v, "CNN  (Audio · 262-D)",                          "#7eb8f7", colors),
        (fuse_v,  f"Fusion  ({aw:.0%} audio · {1-aw:.0%} text)",  "#a78bfa", colors),
    ]
    for ax, (vals, title, tc, bcols) in zip(axes, panels):
        ew = [2.5 if c==em else 0 for c in classes]
        ec_list = ["#111111" if c==em else "none" for c in classes]
        bars = ax.bar(classes, vals, color=bcols, edgecolor=ec_list,
                      linewidth=ew, width=0.58)
        # Glow on predicted bar
        if em in classes:
            gi = classes.index(em)
            ax.bar([classes[gi]], [vals[gi]], color=bcols[gi] if isinstance(bcols,list) else bcols,
                   width=0.58, alpha=0.25,
                   linewidth=0, zorder=0)
        ax.set_facecolor("#FFFFFF")
        ax.set_ylim(0, 115)
        ax.set_ylabel("Probability (%)", color="#1a1a1a", fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold", color="#1A3A6E", pad=10)
        ax.tick_params(colors="#1a1a1a", axis="x", rotation=30, labelsize=9)
        ax.tick_params(colors="#1a1a1a", axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#555555")
        ax.spines["bottom"].set_color("#555555")
        ax.grid(axis="y", alpha=0.3, color="#CCCCCC", linewidth=0.8); ax.set_axisbelow(True)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2,
                    f"{val:.1f}%", ha="center", fontsize=9,
                    color="#1A1A1A", fontweight="bold")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # ── Raw data expander ─────────────────────────────────────────────────
    with st.expander("📊 Raw probability data"):
        st.json({
            "final_emotion":       em,
            "confidence_pct":      round(cf,2),
            "nlp_reliable":        ok,
            "nlp_reason":          R["nlp_reason"],
            "no_speech_prob":      round(R["no_speech_prob"],3),
            "effective_audio_weight": aw,
            "metrics":             mt,
            "nlp_probs":   {k:round(v*100,2) for k,v in R["nlp_probs"].items()},
            "audio_probs": {k:round(v*100,2) for k,v in R["audio_probs"].items()},
            "fusion_probs":{k:round(v*100,2) for k,v in R["fusion_probs"].items()},
            "transcript":  text,
        })

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")
    model_dir = st.text_input(
        "📁 Model Directory",
        value="/content/drive/MyDrive/SER_Project/Seniors_Dataset")
    st.markdown("##### Fusion Weight")
    aw = st.slider("Audio branch weight", 0.0, 1.0, 0.70, 0.05,
        help="Only applies when NLP is reliable. Below 0.5 risks NLP dominating.")
    st.caption(f"Audio: **{aw:.0%}**  ·  Text: **{1-aw:.0%}**")
    if aw < 0.5:
        st.warning("⚠️ Low audio weight. Recommended: ≥ 0.70")
    st.markdown("---")
    st.markdown("##### How NLP Fallback Works")
    st.caption(
        "NLP is **skipped** (CNN used at 100%) when:\n"
        "- Transcript < 3 meaningful words\n"
        "- `no_speech_prob` ≥ 0.6 (silence/noise)\n"
        "- DistilBERT output is near-uniform (max prob < 1/n + 8%)\n\n"
        "This prevents the 20% uniform distribution problem.")
    st.markdown("---")
    load_btn = st.button("🔄  Load / Reload Models", use_container_width=True)

# ─── HEADER ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="ser-header">
  <h1>🎙️ Speech Emotion Recognition</h1>
  <p>Seniors Dataset · CNN 262-D audio + DistilBERT NLP (Whisper small) · Smart NLP fallback · Contribution metrics</p>
</div>""", unsafe_allow_html=True)

# ─── LOAD MODELS ──────────────────────────────────────────────────────────────
MK, WK = "ser_models", "ser_whisper"
if load_btn or MK not in st.session_state:
    if not os.path.isdir(model_dir):
        st.error(f"Directory not found: `{model_dir}`"); st.stop()
    with st.spinner("Loading CNN + DistilBERT ..."):
        try: st.session_state[MK] = load_models(model_dir)
        except Exception as e: st.error(f"Model load failed: {e}"); st.stop()
    with st.spinner("Loading Whisper small (~460 MB first run) ..."):
        try: st.session_state[WK] = load_whisper()
        except Exception as e: st.error(f"Whisper load failed: {e}"); st.stop()
    st.success("All models ready.")

M  = st.session_state.get(MK)
wm = st.session_state.get(WK)

# ─── METRIC CARDS ─────────────────────────────────────────────────────────────
if M:
    ca=M.get("cnn_acc"); na=M.get("nlp_acc"); cc=M["cc"]
    n_mapped=len(M["mapping"])
    c1,c2,c3,c4=st.columns(4)
    for col,label,val,sub in [
        (c1,"CNN Accuracy",  f"{ca*100:.1f}%" if ca else "N/A",     "Audio branch"),
        (c2,"NLP Accuracy",  f"{na*100:.1f}%" if na else "N/A",     "DistilBERT branch"),
        (c3,"Emotions",      str(len(cc)),                           ", ".join(cc)),
        (c4,"NLP→CNN Links", str(n_mapped),
             f"{'All matched' if n_mapped==len(cc) else str(n_mapped)+'/'+str(len(cc))+' matched'}"),
    ]:
        col.markdown(f"""<div class="metric-card">
          <div class="mc-label">{label}</div>
          <div class="mc-value">{val}</div>
          <div class="mc-sub">{sub}</div></div>""", unsafe_allow_html=True)

    if M["mapping"] and len(M["mapping"]) < len(cc):
        st.warning(f"⚠️ Only {len(M['mapping'])}/{len(cc)} NLP labels mapped to CNN labels. Check label encoders.")

# ─── INPUT TABS ───────────────────────────────────────────────────────────────
st.markdown('<div class="sec-title">Input Audio</div>', unsafe_allow_html=True)
t_up, t_mic = st.tabs(["📁  Upload File", "🎤  Record Microphone"])

with t_up:
    upl = st.file_uploader("Drop audio here", type=SUPPORTED, label_visibility="collapsed")
    if upl and M and wm:
        sfx = "."+upl.name.rsplit(".",1)[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=sfx) as tmp:
            tmp.write(upl.read()); tp=tmp.name
        st.audio(tp)
        st.caption(f"📁 {upl.name}  |  {upl.size/1024:.1f} KB  |  {sfx[1:].upper()}")
        if st.button("🔍  Analyse Emotion", use_container_width=False, key="btn_up"):
            st.markdown('<div class="sec-title">Analysis Results</div>', unsafe_allow_html=True)
            pb = st.progress(0, text="Starting ...")
            try:   R = run_inference(tp, M, wm, aw, pb)
            except Exception as e: pb.empty(); st.error(f"Error: {e}"); st.stop()
            pb.empty(); show_results(R, M)
            try: os.unlink(tp)
            except: pass
    elif upl and (not M or not wm):
        st.warning("Models not loaded — click **Load / Reload Models** in sidebar.")
    elif not upl:
        st.markdown("""<div class="drop-box">
          <div style="font-size:2.8rem;">📂</div>
          <p style="color:#374151;margin:8px 0;font-weight:500;">Drag & drop or click to browse</p>
          <p class="drop-hint">WAV · MP3 · MP4 · M4A · FLAC · OGG</p>
        </div>""", unsafe_allow_html=True)

with t_mic:
    st.markdown("""<div class="drop-box">
      <div style="font-size:2.8rem;">🎤</div>
      <p style="color:#374151;margin:8px 0;font-weight:500;">Press <b>Start Recording</b> and speak clearly for 3–5 s</p>
      <p class="drop-hint">Saves as WAV automatically</p>
    </div>""", unsafe_allow_html=True)
    try:
        from audiorecorder import audiorecorder
        seg = audiorecorder("⏺  Start Recording","⏹  Stop Recording","",key="mic")
        if len(seg)>0:
            import io
            buf=io.BytesIO(); seg.export(buf,format="wav"); wb=buf.getvalue()
            st.audio(wb,format="audio/wav")
            st.caption(f"🎙️ {len(seg)/1000:.1f}s · WAV")
            with tempfile.NamedTemporaryFile(delete=False,suffix=".wav") as tmp:
                tmp.write(wb); mp=tmp.name
            if st.button("🔍  Analyse Recording", use_container_width=True, key="btn_mic"):
                if not M or not wm:
                    st.warning("Models not loaded.")
                else:
                    st.markdown('<div class="sec-title">Analysis Results</div>', unsafe_allow_html=True)
                    pb=st.progress(0,text="Starting ...")
                    try:   R=run_inference(mp,M,wm,aw,pb)
                    except Exception as e: pb.empty(); st.error(f"Error: {e}"); st.stop()
                    pb.empty(); show_results(R,M)
                    try: os.unlink(mp)
                    except: pass
    except ImportError:
        st.error("Install streamlit-audiorecorder:\n```\n!pip install streamlit-audiorecorder\n```")

st.markdown("---")
st.markdown(
    '<p style="text-align:center;font-size:.78rem;color:#1e3050;">'
    'Seniors Dataset · CNN 262-D MFCC + DistilBERT + Whisper small · '
    'Smart NLP fallback (case-insensitive mapping · near-uniform detection) · '
    'WAV · MP3 · M4A · FLAC · OGG + Microphone</p>',
    unsafe_allow_html=True)

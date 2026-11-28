"""
ser_engine.py - one engine for English, Hindi and Marathi multimodal SER.

Each language keeps the pipeline of its own multimodal notebook:
  English : CNN (262-D)            + TF-IDF Logistic Regression, Whisper base.en
  Hindi   : RBF-SVM (524-D)        + TF-IDF calibrated SVC,      Whisper base
  Marathi : CNN (262-D, offset 0)  + fine-tuned transformer,     Whisper large-v3 (small on CPU)

Heavy libraries (tensorflow, torch, whisper, transformers) are imported only when a
language is first used, so the app starts fast.
"""

from pathlib import Path
ROOT = Path(__file__).parent

import os, re, json, pickle, subprocess, unicodedata, warnings, tempfile
import numpy as np
import joblib
# load TensorFlow first to avoid the LLVM duplicate-option crash
import tensorflow as tf
import torch, librosa
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- constants
N_MFCC = 40; HOP = 512; FFT = 2048; DUR = 3
UNIFORM_THR = 0.08          # near-uniform text output margin (max < 1/n + 0.08)
NO_SPEECH_THR = 0.6         # Whisper no_speech_prob gate
LANGS = ("en", "hi", "mr")
LANG_NAMES = {"en": "English", "hi": "Hindi (हिन्दी)", "mr": "Marathi (मराठी)"}

CFG_PATH = "/content/ser_config.json"
DEFAULT_CFG = {
    "en": {"dir": "/content/drive/MyDrive/SER_Project/Seniors_Dataset"},
    "hi": {
    "audio_dir": "/content/drive/MyDrive/SER_Project_HINDI/CNN_Output",
    "nlp_dir": "/content/drive/MyDrive/SER_Project_HINDI/Hindi_Dataset"
},
    "mr": {"audio_dir": "/content/drive/MyDrive/SER_Project_RF/Marathi_CNN_Output",
           "nlp_dir":   "/content/drive/MyDrive/SER_Project_RF/Marathi_nlp_output"},
    "whisper_mr": "auto",     # auto = large-v3 on GPU, small on CPU
    "lid_model": "base",      # multilingual Whisper used for language detection
}

# One label dictionary for all three languages (lower-case, NFC-normalised keys)
LABEL_NORM = {
    "happiness": "happy", "joy": "happy", "joyful": "happy", "sadness": "sad",
    "anger": "angry", "fearful": "fear", "disgusted": "disgust", "surprised": "surprise",
    "gussa": "angry", "krodh": "angry", "khush": "happy", "khushi": "happy",
    "udaas": "sad", "dukh": "sad", "dukhi": "sad", "saamanya": "neutral",
    "samanya": "neutral", "tatasth": "neutral", "hairaan": "surprise",
    "aashcharya": "surprise", "ashcharya": "surprise",
    "गुस्सा": "angry", "क्रोध": "angry", "राग": "angry",
    "खुश": "happy", "खुशी": "happy", "प्रसन्न": "happy", "आनंद": "happy", "आनंदी": "happy",
    "उदास": "sad", "दुखी": "sad", "दुःख": "sad", "दुख": "sad", "दुःखी": "sad",
    "सामान्य": "neutral", "तटस्थ": "neutral", "शांत": "calm",
    "आश्चर्य": "surprise", "हैरान": "surprise", "चकित": "surprise", "आश्चर्यचकित": "surprise",
    "भीती": "fear", "भय": "fear",
}

# words that only one of the two Devanagari languages uses (Hindi vs Marathi tie-break)
MR_MARKERS = {"आहे", "आहेत", "नाही", "आणि", "मला", "तुला", "माझा", "माझी", "माझे", "आम्ही",
              "म्हणून", "काय", "कसं", "कसे", "तुम्ही", "होतो", "होती", "करतो", "करते"}
HI_MARKERS = {"है", "हैं", "नहीं", "और", "मुझे", "मैं", "क्या", "था", "थी", "हूँ", "हूं",
              "तुम", "आप", "बहुत", "रहा", "रही", "करता", "करती"}


# ---------------------------------------------------------------- small helpers
def load_cfg(path=CFG_PATH):
    cfg = json.loads(json.dumps(DEFAULT_CFG))
    try:
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    except Exception:
        pass
    return cfg


def _norm(name):
    n = unicodedata.normalize("NFC", str(name)).lower().strip()
    return LABEL_NORM.get(n, n)


def _load_obj(path):
    """pickle first, joblib as fallback (some encoders were saved with one, some with the other)."""
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return joblib.load(path)


def _cuda():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _est_names(est, le):
    """class names in the order predict_proba returns its columns"""
    cls = np.asarray(est.classes_)
    if np.issubdtype(cls.dtype, np.integer):
        return [str(x) for x in le.inverse_transform(cls.astype(int))]
    return [str(x) for x in cls]


def _align(nlp_names, audio_names, who, allow_extra_nlp=False):
    """map NLP column -> audio class index. Hard error on anything that would silently break fusion."""
    a_idx = {c: i for i, c in enumerate(audio_names)}
    mp, unmapped = {}, []
    for i, n in enumerate(nlp_names):
        k = _norm(n)
        if k in a_idx:
            mp[i] = a_idx[k]
        else:
            unmapped.append(str(n))
    used = list(mp.values())
    dups = sorted({audio_names[j] for j in used if used.count(j) > 1})
    missing = [audio_names[j] for j in range(len(audio_names)) if j not in used]
    warn = []
    if unmapped and not allow_extra_nlp:
        raise ValueError(f"{who}: NLP classes with no audio match: {unmapped}")
    if unmapped:
        warn.append(f"{who}: NLP classes dropped (not in audio model): {unmapped}")
    if dups or missing:
        raise ValueError(f"{who}: label alignment broken. Audio classes hit twice: {dups} | "
                         f"audio classes with no NLP class: {missing}")
    return mp, warn


def _to_audio_order(raw, mp, n):
    out = np.zeros(n, dtype=np.float64)
    for ni, ci in mp.items():
        out[ci] += raw[ni]
    s = out.sum()
    return out / s if s > 0 else np.ones(n) / n


def ensure_wav(path):
    if path.lower().endswith(".wav"):
        return path
    fd, dst = tempfile.mkstemp(suffix="_c.wav")
    os.close(fd)
    r = subprocess.run(["ffmpeg", "-y", "-i", path, "-ar", "22050", "-ac", "1", dst],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode != 0 or os.path.getsize(dst) == 0:
        raise RuntimeError("ffmpeg could not convert the audio to WAV")
    return dst


# ---------------------------------------------------------------- audio features
def feats_262(path, offset):
    """mean-only features: MFCC 40, delta 40, delta2 40, chroma 12, mel 128, ZCR 1, RMS 1"""
    import librosa
    d, sr = librosa.load(path, duration=DUR, offset=offset)
    mfcc = librosa.feature.mfcc(y=d, sr=sr, n_mfcc=N_MFCC, hop_length=HOP, n_fft=FFT)
    stft = np.abs(librosa.stft(d, n_fft=FFT, hop_length=HOP))
    return np.hstack([
        np.mean(mfcc.T, 0), np.mean(librosa.feature.delta(mfcc).T, 0),
        np.mean(librosa.feature.delta(mfcc, order=2).T, 0),
        np.mean(librosa.feature.chroma_stft(S=stft, sr=sr).T, 0),
        np.mean(librosa.feature.melspectrogram(y=d, sr=sr, hop_length=HOP, n_fft=FFT).T, 0),
        [float(np.mean(librosa.feature.zero_crossing_rate(d, hop_length=HOP)))],
        [float(np.mean(librosa.feature.rms(y=d, hop_length=HOP)))],
    ]).astype(np.float32)


def feats_524(path, offset=0.5):
    """mean + std of the same blocks (Hindi SVM): 524-D"""
    import librosa
    d, sr = librosa.load(path, duration=DUR, offset=offset)
    mfcc = librosa.feature.mfcc(y=d, sr=sr, n_mfcc=N_MFCC, hop_length=HOP, n_fft=FFT)
    d1 = librosa.feature.delta(mfcc); d2 = librosa.feature.delta(mfcc, order=2)
    stft = np.abs(librosa.stft(d, n_fft=FFT, hop_length=HOP))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
    mel = librosa.feature.melspectrogram(y=d, sr=sr, hop_length=HOP, n_fft=FFT)
    zcr = librosa.feature.zero_crossing_rate(d, hop_length=HOP)
    rms = librosa.feature.rms(y=d, hop_length=HOP)
    f = np.hstack([np.mean(mfcc, 1), np.std(mfcc, 1), np.mean(d1, 1), np.std(d1, 1),
                   np.mean(d2, 1), np.std(d2, 1), np.mean(chroma, 1), np.std(chroma, 1),
                   np.mean(mel, 1), np.std(mel, 1), [np.mean(zcr)], [np.std(zcr)],
                   [np.mean(rms)], [np.std(rms)]]).astype(np.float32)
    if f.shape != (524,):
        raise ValueError(f"audio feature vector has shape {f.shape}, expected (524,)")
    return f


# ---------------------------------------------------------------- text cleaners
def clean_en(text):
    t = str(text).lower()
    t = re.sub(r"\[.*?\]", "", t)
    t = re.sub(r"[^a-zA-Z\s'\-]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def clean_hi(text):
    # same as the Hindi NLP notebook: drop [..] artefacts, keep all Devanagari
    return re.sub(r"\s+", " ", re.sub(r"\[.*?\]", " ", str(text))).strip()


def clean_mr(text):
    # copied from the Marathi multimodal notebook (the bracket regex there is a character
    # class, so it also removes . * ? - kept as is because the model was trained on this text)
    t = unicodedata.normalize("NFC", str(text))
    t = re.sub(r"[​‌‍﻿]", "", t)
    t = re.sub(r"[\[.*?\]]", " ", t)
    t = re.sub(r"[।॥]", " ", t)
    t = re.sub(r"[०-९0-9]", " ", t)
    t = re.sub(r"[^ऀ-ॿa-zA-Z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def words_en(text):
    return [w for w in re.sub(r"[^a-zA-Z\s]", "", str(text).lower()).split() if len(w) > 2]


# ---------------------------------------------------------------- required files
def required_files(lang, cfg):
    if lang == "en":
        d = cfg["en"]["dir"]
        names = ["final_model.keras", "final_scaler.pkl", "label_encoder.pkl",
                 "nlp_tfidf_vectorizer.pkl", "nlp_lr_model.pkl", "nlp_label_encoder.pkl"]
        return [os.path.join(d, n) for n in names]
    if lang == "hi":
        a, n = cfg["hi"]["audio_dir"], cfg["hi"]["nlp_dir"]
        return ([os.path.join(a, x) for x in ("final_svm_model.pkl", "final_svm_scaler.pkl",
                                              "final_svm_label_encoder.pkl")] +
                [os.path.join(n, x) for x in ("nlp_tfidf_vectorizer.pkl", "nlp_svc_model.pkl",
                                              "nlp_label_encoder.pkl")])
    if lang == "mr":
        a, n = cfg["mr"]["audio_dir"], cfg["mr"]["nlp_dir"]
        scaler = os.path.join(a, "scaler_full.pkl")
        if not os.path.exists(scaler):
            scaler = os.path.join(a, "final_scaler.pkl")
        return [os.path.join(a, "final_model.keras"), scaler, os.path.join(a, "label_encoder.pkl"),
                os.path.join(n, "best_finetuned_model"), os.path.join(n, "label_encoder.pkl")]
    raise ValueError(f"unknown language {lang!r}")


def check_language(lang, cfg):
    missing = [p for p in required_files(lang, cfg) if not os.path.exists(p)]
    return (len(missing) == 0), missing


# ---------------------------------------------------------------- language bundles
_BUNDLES, _WH = {}, {}


def clear_cache():
    _BUNDLES.clear(); _WH.clear()


def get_whisper(name):
    if name not in _WH:
        import whisper
        _WH[name] = whisper.load_model(name)
    return _WH[name]


def whisper_name(lang, cfg):
    if lang == "en":
        return "base.en"
    if lang == "hi":
        return "base"
    w = cfg.get("whisper_mr", "auto")
    return ("large-v3" if _cuda() else "small") if w == "auto" else w


def _load_en(cfg):
    d = cfg["en"]["dir"]
    from tensorflow.keras.models import load_model
    cnn = load_model(os.path.join(d, "final_model.keras"), compile=False)
    sc = _load_obj(os.path.join(d, "final_scaler.pkl"))
    cle = _load_obj(os.path.join(d, "label_encoder.pkl"))
    tfidf = joblib.load(os.path.join(d, "nlp_tfidf_vectorizer.pkl"))
    lr = joblib.load(os.path.join(d, "nlp_lr_model.pkl"))
    nle = _load_obj(os.path.join(d, "nlp_label_encoder.pkl"))
    classes = [_norm(c) for c in cle.classes_]
    n = len(classes)
    nf = len(tfidf["word"].vocabulary_) + len(tfidf["char"].vocabulary_)
    if nf != lr.coef_.shape[1]:
        raise RuntimeError(f"English TF-IDF has {nf} features but the LR model expects {lr.coef_.shape[1]}")
    mp, warn = _align(_est_names(lr, nle), classes, "English")
    from scipy.sparse import hstack

    def audio_probs(path):
        x = sc.transform(feats_262(path, 0.5).reshape(1, -1)).reshape(1, -1, 1).astype(np.float32)
        return np.asarray(cnn.predict(x, verbose=0)[0], dtype=np.float64)

    def text_probs(text):
        X = hstack([tfidf["word"].transform([text]), tfidf["char"].transform([text])]).tocsr()
        return _to_audio_order(lr.predict_proba(X)[0], mp, n)

    alpha = 0.70
    try:
        with open(os.path.join(d, "multimodal_metadata.json")) as f:
            alpha = float(json.load(f)["alpha"])
    except Exception:
        pass
    return dict(lang="en", classes=classes, audio_name="CNN", audio_desc="CNN · 262-D",
                nlp_name="Logistic Regression", clean=clean_en, words=words_en, min_words=3,
                audio_probs=audio_probs, text_probs=text_probs, default_aw=alpha,
                whisper_lang="en", whisper_prompt=None, warnings=warn,
                gate_desc="fewer than 3 words, no_speech_prob ≥ 0.6, or near-uniform LR output")


def _load_hi(cfg):
    a, nd = cfg["hi"]["audio_dir"], cfg["hi"]["nlp_dir"]
    svm = _load_obj(os.path.join(a, "final_svm_model.pkl"))
    sc = _load_obj(os.path.join(a, "final_svm_scaler.pkl"))
    ale = _load_obj(os.path.join(a, "final_svm_label_encoder.pkl"))
    tfidf = joblib.load(os.path.join(nd, "nlp_tfidf_vectorizer.pkl"))
    svc = joblib.load(os.path.join(nd, "nlp_svc_model.pkl"))
    nle = _load_obj(os.path.join(nd, "nlp_label_encoder.pkl"))
    classes = [_norm(c) for c in ale.classes_]
    n = len(classes)
    for obj, what in ((svm, "SVM"), (sc, "SVM scaler")):
        k = getattr(obj, "n_features_in_", None)
        if k is not None and int(k) != 524:
            raise RuntimeError(f"Hindi {what} expects {k} features, the extractor makes 524")
    nf = len(tfidf["word"].vocabulary_) + len(tfidf["char"].vocabulary_)
    k = getattr(svc, "n_features_in_", None)
    if k is not None and int(k) != nf:
        raise RuntimeError(f"Hindi TF-IDF has {nf} features but the SVC expects {k}")
    mp, warn = _align(_est_names(svc, nle), classes, "Hindi")
    from scipy.sparse import hstack
    svm_cls = np.asarray(svm.classes_).reshape(-1)

    def audio_probs(path):
        x = np.asarray(sc.transform(feats_524(path).reshape(1, -1)), dtype=np.float32)
        raw = np.asarray(svm.predict_proba(x)[0], dtype=np.float64).reshape(-1)
        out = np.zeros(n, dtype=np.float64)
        for pos, c in enumerate(svm_cls):
            if np.issubdtype(svm_cls.dtype, np.integer):
                idx = int(c)
            else:
                idx = classes.index(_norm(c))
            out[idx] = raw[pos]
        return out

    def text_probs(text):
        X = hstack([tfidf["word"].transform([text]), tfidf["char"].transform([text])]).tocsr()
        return _to_audio_order(np.asarray(svc.predict_proba(X)[0], dtype=np.float64), mp, n)

    return dict(lang="hi", classes=classes, audio_name="SVM", audio_desc="RBF-SVM · 524-D",
                nlp_name="Calibrated SVC", clean=clean_hi,
                words=lambda t: [w for w in clean_hi(t).split() if len(w) > 2], min_words=3,
                audio_probs=audio_probs, text_probs=text_probs, default_aw=0.70,
                whisper_lang="hi", whisper_prompt=None, warnings=warn,
                gate_desc="fewer than 3 words, no_speech_prob ≥ 0.6, or near-uniform SVC output")


def _load_mr(cfg):
    a, nd = cfg["mr"]["audio_dir"], cfg["mr"]["nlp_dir"]
    from tensorflow.keras.models import load_model
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    cnn = load_model(os.path.join(a, "final_model.keras"), compile=False)
    scaler_path = [p for p in required_files("mr", cfg) if p.endswith(".pkl")][0]
    sc = _load_obj(scaler_path)
    cle = _load_obj(os.path.join(a, "label_encoder.pkl"))
    mdir = os.path.join(nd, "best_finetuned_model")
    tok = AutoTokenizer.from_pretrained(mdir)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(mdir).to(dev).eval()
    nle = _load_obj(os.path.join(nd, "label_encoder.pkl"))
    classes = [_norm(c) for c in cle.classes_]
    n = len(classes)
    nlp_names = [str(c) for c in nle.classes_]
    if model.config.num_labels != len(nlp_names):
        raise RuntimeError(f"Marathi transformer has {model.config.num_labels} outputs but the label "
                           f"encoder has {len(nlp_names)} classes")
    mp, warn = _align(nlp_names, classes, "Marathi", allow_extra_nlp=True)

    def audio_probs(path):
        x = sc.transform(feats_262(path, 0).reshape(1, -1)).reshape(1, -1, 1).astype(np.float32)
        return np.asarray(cnn.predict(x, verbose=0)[0], dtype=np.float64)

    def text_probs(text):
        if not text.strip():
            return np.ones(n) / n
        enc = tok(text, max_length=128, padding="max_length", truncation=True, return_tensors="pt")
        with torch.no_grad():
            lg = model(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev)).logits
        return _to_audio_order(torch.softmax(lg, dim=1).cpu().numpy()[0], mp, n)

    return dict(lang="mr", classes=classes, audio_name="CNN", audio_desc="CNN · 262-D",
                nlp_name="Transformer", clean=clean_mr,
                words=lambda t: [w for w in clean_mr(t).split() if len(w) >= 2], min_words=1,
                audio_probs=audio_probs, text_probs=text_probs, default_aw=0.50,
                whisper_lang="mr", whisper_prompt="हे मराठी भाषेतील वाक्य आहे.", warnings=warn,
                gate_desc="empty transcript, no_speech_prob ≥ 0.6, or near-uniform transformer output "
                          "(the Marathi notebook itself has no gate; 50/50 fusion is its default)")


_LOADERS = {"en": _load_en, "hi": _load_hi, "mr": _load_mr}


def get_bundle(lang, cfg):
    key = (lang, json.dumps(cfg.get(lang, {}), sort_keys=True), whisper_name(lang, cfg))
    if key not in _BUNDLES:
        for k in [k for k in _BUNDLES if k[0] == lang]:
            del _BUNDLES[k]
        b = _LOADERS[lang](cfg)
        b["whisper_name"] = whisper_name(lang, cfg)
        _BUNDLES[key] = b
    return _BUNDLES[key]


# ---------------------------------------------------------------- language detection
def marker_score(text, lang):
    toks = set(re.findall(r"[ऀ-ॿ]+", str(text)))
    s = len(toks & (MR_MARKERS if lang == "mr" else HI_MARKERS))
    if lang == "mr" and "ळ" in str(text):
        s += 1
    return s


def detect_language(wav, cfg, candidates=LANGS):
    """Whisper language-ID probabilities, restricted to the supported languages and renormalised."""
    import whisper
    m = get_whisper(cfg.get("lid_model", "base"))
    audio = whisper.pad_or_trim(whisper.load_audio(wav))
    try:
        mel = whisper.log_mel_spectrogram(audio, n_mels=getattr(m.dims, "n_mels", 80))
    except TypeError:
        mel = whisper.log_mel_spectrogram(audio)
    # the model is fp16 on GPU: the mel must have the same dtype or the encoder fails
    try:
        dt = next(m.parameters()).dtype
    except Exception:
        dt = None
    mel = mel.to(m.device)
    if dt is not None:
        mel = mel.to(dt)
    _, probs = m.detect_language(mel)
    sel = {l: float(probs.get(l, 0.0)) for l in candidates}
    s = sum(sel.values()) or 1.0
    out = {l: v / s for l, v in sel.items()}
    out["_covered"] = s          # share of Whisper's probability that fell on en/hi/mr
    return out


def auto_language(wav, cfg):
    probs = detect_language(wav, cfg)
    covered = probs.pop("_covered", 1.0)
    top = max(probs, key=probs.get)
    note, method = "", "whisper language-ID"
    if covered < 0.5:
        note = (f"Only {covered*100:.0f}% of Whisper's language score is on English/Hindi/Marathi, "
                "the clip may be in another language. ")
    if top in ("hi", "mr") and abs(probs["hi"] - probs["mr"]) < 0.35:
        # Hindi and Marathi sound close and share a script: check typical words of each
        other = "mr" if top == "hi" else "hi"
        m = get_whisper(cfg.get("lid_model", "base"))
        t = m.transcribe(wav, language=top, fp16=_cuda(), condition_on_previous_text=False)["text"]
        s_top, s_other = marker_score(t, top), marker_score(t, other)
        if s_other >= 2 and s_other > s_top:
            note += f"Hindi/Marathi were close; word check ({s_other} vs {s_top} typical words) chose {LANG_NAMES[other]}"
            top, method = other, "whisper language-ID + word check"
        else:
            note += "Hindi/Marathi were close; word check did not change the result"
    return {"lang": top, "confidence": probs[top], "probs": probs, "note": note.strip(), "method": method, "covered": covered}


# ---------------------------------------------------------------- main entry
def reliability(b, transcript, nlp_probs, no_sp):
    n = len(b["classes"]); reasons = []
    nw = len(b["words"](transcript))
    if nw < b["min_words"]:
        reasons.append(f"transcript too short ({nw} words < {b['min_words']})")
    if no_sp >= NO_SPEECH_THR:
        reasons.append(f"high no_speech_prob ({no_sp:.3f} ≥ {NO_SPEECH_THR})")
    mx = float(np.max(nlp_probs))
    if mx < 1 / n + UNIFORM_THR:
        reasons.append(f"near-uniform (max={mx:.3f} < {1/n + UNIFORM_THR:.3f})")
    return (not reasons), ("ok" if not reasons else "; ".join(reasons))


def analyse(audio_path, lang="auto", cfg=None, aw=None, detected=None, progress=None):
    """lang: 'auto' | 'en' | 'hi' | 'mr'.  aw: audio weight or None for the language default."""
    cfg = cfg or load_cfg()
    pr = (lambda v, t: progress(v, t)) if progress else (lambda v, t: None)
    wav = ensure_wav(audio_path)

    det, mode = None, "manual"
    if lang == "auto":
        mode = "auto"
        pr(6, "Detecting language ...")
        det = detected or auto_language(wav, cfg)
        lang = det["lang"]
    if lang not in LANGS:
        raise ValueError(f"unsupported language {lang!r}")
    ok_files, missing = check_language(lang, cfg)
    if not ok_files:
        raise FileNotFoundError(f"{LANG_NAMES[lang]} model files not found:\n" + "\n".join(missing))

    pr(18, f"Loading {LANG_NAMES[lang]} models ...")
    b = get_bundle(lang, cfg)
    classes, n = b["classes"], len(b["classes"])
    set_aw = b["default_aw"] if aw is None else float(aw)

    pr(32, f"Transcribing (Whisper {b['whisper_name']}, language={b['whisper_lang']}) ...")
    wm = get_whisper(b["whisper_name"])
    kw = dict(language=b["whisper_lang"], fp16=_cuda(), condition_on_previous_text=False)
    if b["whisper_prompt"]:
        kw["initial_prompt"] = b["whisper_prompt"]
    res = wm.transcribe(wav, **kw)
    text = str(res.get("text", "")).strip()
    segs = res.get("segments", [])
    no_sp = float(np.mean([s.get("no_speech_prob", 0.0) for s in segs])) if segs else 0.0

    pr(58, f"Running {b['nlp_name']} on the transcript ...")
    nlp_p = np.asarray(b["text_probs"](b["clean"](text)), dtype=np.float64)
    ok, reason = reliability(b, text, nlp_p, no_sp)

    pr(75, f"Running {b['audio_name']} on the audio ...")
    aud_p = np.asarray(b["audio_probs"](wav), dtype=np.float64)

    pr(92, "Fusing ...")
    eaw = set_aw if ok else 1.0
    fus = eaw * aud_p + (1 - eaw) * nlp_p
    idx = int(np.argmax(fus)); em = classes[idx]; cf = float(fus[idx]) * 100
    ai = int(np.argmax(aud_p)); ni = int(np.argmax(nlp_p))
    ent = -np.sum(nlp_p * np.log(nlp_p + 1e-9))
    pr(100, "Done")
    d = lambda v: {c: float(v[i]) for i, c in enumerate(classes)}
    return {
        "language": lang, "language_name": LANG_NAMES[lang], "lang_mode": mode, "detection": det,
        "classes": classes, "text": text, "final_emotion": em, "confidence": cf,
        "nlp_reliable": ok, "nlp_reason": reason, "no_speech_prob": no_sp,
        "audio_weight": eaw, "set_weight": set_aw,
        "audio_probs": d(aud_p), "nlp_probs": d(nlp_p), "fusion_probs": d(fus),
        "audio_name": b["audio_name"], "audio_desc": b["audio_desc"], "nlp_name": b["nlp_name"],
        "whisper_model": b["whisper_name"], "gate_desc": b["gate_desc"], "warnings": b["warnings"],
        "metrics": {
            "audio_prediction": classes[ai], "audio_confidence": round(float(aud_p[ai]) * 100, 2),
            "nlp_prediction": classes[ni], "nlp_confidence": round(float(nlp_p[ni]) * 100, 2),
            "fusion_prediction": em, "fusion_confidence": round(cf, 2),
            "confidence_delta": round(cf - float(aud_p[ai]) * 100, 2),
            "audio_nlp_agree": (classes[ai] == classes[ni]) if ok else None,
            "nlp_informativeness": round((1 - ent / np.log(n)) * 100, 1),
            "nlp_on_pred": round(float(nlp_p[idx]) * 100, 1),
        },
    }


def read_metrics(lang, cfg):
    """accuracy numbers saved by the notebooks, if present (None otherwise). Nothing is estimated."""
    out = {"audio": None, "nlp": None, "fusion": None}
    if lang != "en":
        return out
    d = cfg["en"]["dir"]

    def rj(name):
        try:
            with open(os.path.join(d, name)) as f:
                return json.load(f)
        except Exception:
            return {}
    out["audio"] = rj("metadata.json").get("final_test_accuracy")
    out["nlp"] = rj("nlp_metadata.json").get("lr_test_acc")
    tm = rj("multimodal_metadata.json").get("test_metrics", {})
    for k, v in tm.items():
        if k.startswith("Fusion"):
            out["fusion"] = v.get("accuracy")
    return out

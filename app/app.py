import os, sys, io, csv, pickle, time
import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.audio_utils import load_audio
from src.fingerprint import compute_spectrogram, get_peaks, identify, _paired_hashes
from scipy.ndimage import maximum_filter

st.set_page_config(
    page_title="EE200 Audio Fingerprinter",
    page_icon="🎵",
    layout="wide"
)

st.title("🎶 EE200 Audio Fingerprinting System")
st.caption("Shazam-like audio identification — Paired-hash fingerprinting over STFT constellation maps")

DB_PATH = os.path.join(os.path.dirname(__file__), "song_db.pkl")

@st.cache_resource
def load_db():
    with open(DB_PATH, "rb") as f:
        payload = pickle.load(f)
    return payload["db"], payload["sr"], payload["songs"]

try:
    db, SR, song_list = load_db()
    st.success(f"✅ Database loaded — {len(song_list)} songs, {len(db):,} unique fingerprints")
except FileNotFoundError:
    st.error("song_db.pkl not found — run `python build_db.py` first.")
    st.stop()

mode = st.radio("Mode", ["Single Clip", "Batch Recognition"], horizontal=True)

def plot_spectrogram(S, sr, title="Spectrogram"):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.imshow(S[:256], origin="lower", aspect="auto",
              cmap="inferno", extent=[0, S.shape[1] * 512 / sr, 0, sr / 2 / 1000])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (kHz)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_constellation(S, peaks, sr, title="Constellation Map"):
    t_peaks = np.array([p[0] for p in peaks]) * (512 / sr)
    f_peaks = np.array([p[1] for p in peaks]) * (sr / 2048) / 1000

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.scatter(t_peaks, f_peaks, s=2, c="#2563eb", alpha=0.7)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (kHz)")
    ax.set_title(f"{title}  ({len(peaks):,} peaks)")
    ax.set_ylim(0, sr / 2 / 1000)
    fig.tight_layout()
    return fig


def plot_offset_histogram(query_audio, sr, db, best_match):
    from collections import defaultdict
    from src.fingerprint import compute_spectrogram, get_peaks, _paired_hashes
    _, _, S = compute_spectrogram(query_audio, sr)
    peaks = get_peaks(S)
    q_hashes = _paired_hashes(peaks)

    hist = defaultdict(int)
    for h, qt in q_hashes:
        if h not in db:
            continue
        for song_name, dt in db[h]:
            if song_name == best_match:
                hist[dt - qt] += 1

    if not hist:
        return None

    offsets = sorted(hist.keys())
    counts  = [hist[o] for o in offsets]
    peak_offset = offsets[counts.index(max(counts))]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(offsets, counts, width=1, color="#2563eb", alpha=0.7)
    ax.axvline(peak_offset, color="red", lw=1.5, ls="--",
               label=f"Peak offset = {peak_offset}")
    ax.set_xlabel("Time offset (frame units)")
    ax.set_ylabel("Hash matches")
    ax.set_title(f"Offset Histogram — {best_match}")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def fingerprint_uploaded_file(uploaded_file, sr_target):
    suffix = ".wav" if uploaded_file.name.lower().endswith(".wav") else ".mp3"
    tmp_path = f"/tmp/{uploaded_file.name}"
    with open(tmp_path, "wb") as f:
        f.write(uploaded_file.read())
    y, sr = load_audio(tmp_path, sr=sr_target)
    return y, sr


if "Single" in mode:
    st.header("Single Clip Recognition")
    uploaded = st.file_uploader("Upload an audio clip (WAV or MP3)", type=["wav", "mp3"])

    if uploaded:
        with st.spinner("Loading audio …"):
            y, sr = fingerprint_uploaded_file(uploaded, SR)

        st.audio(uploaded)
        st.info(f"Duration: {len(y)/sr:.1f}s  |  Sample rate: {sr} Hz  |  Samples: {len(y):,}")

        with st.spinner("Fingerprinting …"):
            t0 = time.time()
            _, _, S = compute_spectrogram(y, sr)
            peaks   = get_peaks(S)
            best, scores = identify(y, sr, db, use_paired=True)
            elapsed = time.time() - t0

        if best:
            conf = scores[best]
            top5 = sorted(scores.items(), key=lambda x: -x[1])[:5]

            col1, col2 = st.columns([2, 1])
            with col1:
                st.success(f"### 🎵 Identified: **{best}**")
                st.metric("Confidence (peak offset matches)", conf)
                st.metric("Identification time", f"{elapsed:.2f}s")
            with col2:
                st.write("**Top 5 candidates:**")
                for name, score in top5:
                    st.write(f"`{score:4d}` {name}")
        else:
            st.error("No match found.")

        st.subheader("Visualisations")
        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(plot_spectrogram(S, sr, "STFT Spectrogram"))
        with c2:
            st.pyplot(plot_constellation(S, peaks, sr, "Constellation Map"))

        if best:
            st.pyplot(plot_offset_histogram(y, sr, db, best))


else:
    st.header("Batch Recognition")
    st.markdown(
        "Upload **multiple audio files** (WAV or MP3) at once. "
        "The app will fingerprint each one and produce a downloadable `results.csv`."
    )

    uploaded_files = st.file_uploader(
        "Upload audio clips",
        type=["wav", "mp3"],
        accept_multiple_files=True
    )

    if uploaded_files:
        st.info(f"Found {len(uploaded_files)} file(s) to process.")

        if st.button("Run Batch Recognition"):
            results = []
            prog = st.progress(0)
            status = st.empty()

            for i, uf in enumerate(uploaded_files):
                fname = uf.name
                try:
                    y, sr = fingerprint_uploaded_file(uf, SR)
                    pred, _ = identify(y, sr, db, use_paired=True)
                    prediction = pred if pred else "UNKNOWN"
                except Exception as e:
                    prediction = f"ERROR: {e}"
                results.append((fname, prediction))
                prog.progress((i + 1) / len(uploaded_files))
                status.text(f"Processing {i+1}/{len(uploaded_files)}: {fname} → {prediction}")

            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["filename", "prediction"])
            writer.writerows(results)
            csv_bytes = buf.getvalue().encode()

            st.success(f"✅ Done! {len(results)} files processed.")
            st.download_button(
                "⬇️ Download results.csv",
                data=csv_bytes,
                file_name="results.csv",
                mime="text/csv"
            )

            st.dataframe({
                "filename":   [r[0] for r in results],
                "prediction": [r[1] for r in results]
            })
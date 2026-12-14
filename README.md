# EE200 Audio Fingerprinting : Q3

Shazam-like audio identification system for the EE200 Signals, Systems & Networks project.

## Acknowledgements

Special thanks to my co-author, **[Samyak Yadav](https://github.com/ysamyak2050-hash)**, for his valuable contributions to code implementation, debugging, and project development.

## Project Structure

```text
.
├── src/
│   ├── fingerprint.py    # Core algorithm: STFT → constellation → paired-hash → identify
│   ├── effects.py        # Noise, pitch-shift, time-stretch (from scratch)
│   └── audio_utils.py    # Audio loading via librosa/ffmpeg
├── app/
│   ├── app.py            # Streamlit web app (Q3B)
│   └── song_db.pkl       # Pre-built fingerprint database
├── build_db.py           # Builds the fingerprint database
├── EE200_Q3_Report.pdf   # Final PDF report
├── requirements.txt      # Python dependencies
├── packages.txt          # System packages (ffmpeg) for Streamlit Cloud
└── README.md
```
## Quick Start (local, before running on local make data/songs directory on the root containing all the songs, if u want to build the fingerprint indexes)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Build the database (only needed once, or after adding songs)
python build_db.py

# 3. Run the Streamlit app
streamlit run app/app.py

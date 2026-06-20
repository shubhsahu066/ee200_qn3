import os, sys, pickle, time
sys.path.insert(0, os.path.dirname(__file__))

from src.audio_utils import load_audio
from src.fingerprint import compute_spectrogram, get_peaks, build_db

SONGS_DIR = "data/songs"
DB_PATH   = "app/song_db.pkl"
SR        = 22050


def main():
    songs = {}
    files = sorted(f for f in os.listdir(SONGS_DIR) if f.endswith(".mp3"))
    print(f"Indexing {len(files)} songs …")
    t0 = time.time()

    for i, fname in enumerate(files, 1):
        path = os.path.join(SONGS_DIR, fname)
        name = os.path.splitext(fname)[0]
        try:
            y, sr = load_audio(path, sr=SR)
            songs[name] = (y, sr)
            if i % 10 == 0:
                print(f"  Loaded {i}/{len(files)} ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"  WARN: skipping {fname}: {e}")

    print(f"Building paired-hash DB …")
    db = build_db(songs, use_paired=True)
    total_hashes = sum(len(v) for v in db.values())
    print(f"  {total_hashes:,} hash entries, {len(db):,} unique hashes")

    os.makedirs("app", exist_ok=True)
    with open(DB_PATH, "wb") as f:
        pickle.dump({"db": db, "sr": SR, "songs": list(songs.keys())}, f)
    print(f"Saved to {DB_PATH}  ({os.path.getsize(DB_PATH)/1e6:.1f} MB)")
    print(f"Total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

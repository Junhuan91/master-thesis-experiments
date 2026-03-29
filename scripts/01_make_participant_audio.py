 # scripts/01_make_participant_audio.py
import pandas as pd
import numpy as np
from pathlib import Path
import soundfile as sf
import yaml
import librosa

def load_yaml(p):
    with open(p) as f:
        return yaml.safe_load(f)

def get_dir_and_base_id(participant_str: str):
    s = str(participant_str).strip()
    if not s.endswith("_P"):
        return f"{s}_P", s
    return s, s.split("_")[0]

def detect_sep(csv_path: Path):
    # read the first line and determine the separator
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline()
    if "\t" in header:
        return "\t"


    if "," in header:
        return ","
    if ";" in header:
        return ";"
    # safety net: any blank space
    return r"\s+"

def safe_slice(audio: np.ndarray, sr: int, start_s: float, stop_s: float):
    n = len(audio)
    s = max(0, int(round(start_s * sr)))
    e = min(n, int(round(stop_s * sr)))
    if e <= s:
        return None
    return audio[s:e]

def main():
    cfg = load_yaml("configs/default.yaml")

    data_root = Path(cfg["data_root"])
    meta_csv  = Path(cfg["meta_csv"])
    out_dir   = Path(cfg["participant_wavs_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    sr_target = int(cfg.get("sr", 16000))

    meta = pd.read_csv(meta_csv)
    meta.columns = [str(c).strip().lower() for c in meta.columns]
    if "participant" not in meta.columns:
        raise KeyError(f"{meta_csv} missing 'participant' column，actual column name：{list(meta.columns)}")

    n_ok = n_skip = n_empty = 0

    for pid in meta["participant"]:
        dir_id, base_id = get_dir_and_base_id(pid)
        wav_path = data_root / dir_id / f"{base_id}_AUDIO.wav"
        csv_path = data_root / dir_id / f"{base_id}_TRANSCRIPT.csv"

        if not wav_path.exists() or not csv_path.exists():
            print(f"skip (missing) {dir_id} | tried: {wav_path.name}, {csv_path.name}")
            n_skip += 1
            continue

        # read audio（convert to mono、resample if necessary）
        audio, sr = sf.read(wav_path, always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != sr_target:
            audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=sr_target)
            sr = sr_target

        # read transcript：TSV
        df = pd.read_csv(csv_path, sep="\t", engine="python", encoding="utf-8-sig")
        df.columns = [str(c).replace("\ufeff", "").strip().lower() for c in df.columns]

        need = ["start_time", "stop_time", "speaker", "value"]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise KeyError(f"{csv_path} missing column {missing}，actual column name：{list(df.columns)}")

# only keep Participant
        mask_part = df["speaker"].astype(str).str.strip().str.lower().eq("participant")
        df_part = df.loc[mask_part, ["start_time", "stop_time"]]



        if df_part.empty:
            print(f"empty participant speech: {dir_id}")
            n_empty += 1
            out_wav = out_dir / f"{base_id}_participant.wav"
            sf.write(out_wav, np.zeros(0, dtype=np.float32), sr_target)
            continue

        # cut and concatenate
        segs = []
        for s, e in df_part.itertuples(index=False):
            try:
                s_f = float(s); e_f = float(e)
            except Exception:
                continue
            seg = safe_slice(audio, sr, s_f, e_f)
            if seg is not None and len(seg) > 0:
                segs.append(seg)

        merged = np.concatenate(segs) if segs else np.zeros(0, dtype=audio.dtype)
        out_wav = out_dir / f"{base_id}_participant.wav"
        sf.write(out_wav, merged, sr)
        n_ok += 1
        print(f"done {base_id} -> {out_wav}  (segments={len(segs)}, seconds={len(merged)/sr:.1f})")

    print(f"finished：succeed {n_ok}；empty {n_empty}；non-exist files {n_skip}")

if __name__ == "__main__":
    main()


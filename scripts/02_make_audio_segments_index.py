'''
import pandas as pd
from pathlib import Path
import yaml, soundfile as sf

def main():
    cfg = yaml.safe_load(open("configs/default.yaml"))
    in_dir = Path(cfg["participant_wavs_dir"])
    out_csv = Path(cfg["segments_index_csv"]); out_csv.parent.mkdir(parents=True, exist_ok=True)
    win, hop, sr = cfg["win_sec"], cfg["hop_sec"], cfg["sr"]

    rows = []
    for wav in sorted(in_dir.glob("*_participant.wav")):
        pid = int(wav.name.split("_")[0])
        audio, _sr = sf.read(wav); assert _sr == sr
        dur = len(audio)/sr
        t=0.0
        while t + win <= dur + 1e-9:
            rows.append({"participant": pid, "start": round(t,3), "stop": round(t+win,3)})
            t += hop
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("segments indexed ->", out_csv)

if __name__=="__main__":
    main()

'''
import pandas as pd
from pathlib import Path
import yaml
import soundfile as sf

def norm_ids(pid):
    """标准化被试ID"""
    s = str(pid).strip()
    if s.endswith("_P"):
        base = s.split("_")[0]
        return s, base, int(base)
    return f"{s}_P", s, int(s)

def main():
    cfg = yaml.safe_load(open("../configs/default.yaml"))

    # 加载元数据以获取target信息
    meta = pd.read_csv(cfg["meta_csv"])
    meta.columns = [str(c).strip().lower() for c in meta.columns]
    meta["_dir"], meta["_base"], meta["_base_int"] = zip(*meta["participant"].map(norm_ids))
    meta["subset"] = meta["subset"].astype(str).str.strip().str.lower()

    # 创建映射
    base2subset = dict(zip(meta["_base_int"], meta["subset"]))
    base2target = dict(zip(meta["_base_int"], meta["target"]))

    in_dir = Path(cfg["participant_wavs_dir"])
    out_csv = Path("../run/segments_index.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    win, hop, sr = cfg["win_sec"], cfg["hop_sec"], cfg["sr"]

    rows = []
    for wav in sorted(in_dir.glob("*_participant.wav")):
        pid = int(wav.name.split("_")[0])

        # 获取该被试的标签信息
        if pid not in base2subset:
            print(f"警告: 找不到被试 {pid} 的元数据，跳过")
            continue

        subset = base2subset[pid]
        target = base2target[pid]

        try:
            audio, _sr = sf.read(wav)  # 修复: _sr 而不是 *sr
            assert _sr == sr, f"采样率不匹配: {_sr} vs {sr}"

            dur = len(audio) / sr
            t = 0.0
            segment_id = 0

            while t + win <= dur + 1e-9:
                rows.append({
                    "participant": pid,
                    "segment_id": segment_id,
                    "start": round(t, 3),
                    "stop": round(t + win, 3),
                    "subset": subset,      # 添加subset信息
                    "target": target       # 添加target信息
                })
                t += hop
                segment_id += 1

        except Exception as e:
            print(f"处理 {pid} 时出错: {e}")
            continue

    segments_df = pd.DataFrame(rows)
    segments_df.to_csv(out_csv, index=False)

    print(f"segments indexed -> {out_csv}")
    print(f"总共创建了 {len(segments_df)} 个切片")
    print("数据集分布:", segments_df["subset"].value_counts().to_dict())
    print("标签分布:", segments_df["target"].value_counts().to_dict())

if __name__ == "__main__":
    main()





























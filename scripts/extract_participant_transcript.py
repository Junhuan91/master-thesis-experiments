import os
from pathlib import Path

ROOT_DIR = "/nfs/scratch/dmamontov/daicwoz"   # 原始 DAIC-WOZ 数据路径
OUTPUT_DIR = "/nfs/scratch/jtan/daicwoz_participant/participant_transcripts"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def process_single_participant(folder_path: str):
    folder_name = os.path.basename(folder_path)
    pid = folder_name.split("_")[0]  # "300_P" -> "300"

    transcript_path = os.path.join(folder_path, f"{pid}_TRANSCRIPT.csv")
    if not os.path.exists(transcript_path):
        print(f"[WARN] Missing transcript for {folder_name}")
        return None, pid

    participant_texts = []

    try:
        with open(transcript_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception as e:
        print(f"[ERROR] Cannot read {transcript_path}: {e}")
        return None, pid

    if not lines:
        print(f"[WARN] Empty transcript file: {transcript_path}")
        return None, pid

    # 跳过 header
    data_lines = lines[1:]

    for line in data_lines:
        line = line.strip()
        if not line:
            continue

        # 按空白分割（最稳健）
        parts = line.split()
        if len(parts) < 4:
            continue

        start = parts[0]
        stop = parts[1]
        speaker = parts[2]
        value = " ".join(parts[3:]).strip()

        if speaker.lower() == "participant" and value:
            participant_texts.append(value)

    if not participant_texts:
        print(f"[WARN] No participant text found in {transcript_path}")
        return None, pid

    full_text = " ".join(participant_texts)
    return full_text, pid


def main():
    root = Path(ROOT_DIR)
    folders = sorted(root.glob("*_P"))

    print(f"Found {len(folders)} participant folders.")

    n_ok = 0
    for folder in folders:
        full_text, pid = process_single_participant(str(folder))
        if full_text is None:
            continue

        out_path = os.path.join(OUTPUT_DIR, f"{pid}.txt")
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(full_text)
            print(f"[OK] Saved: {out_path}")
            n_ok += 1
        except Exception as e:
            print(f"[ERROR] Failed to save {out_path}: {e}")

    print(f"Done. Successfully created transcripts for {n_ok} participants.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import pandas as pd
import torch
import torchaudio
from tqdm import tqdm
from transformers import AutoFeatureExtractor, AutoModel

# ===========================
#      CONFIG
# ===========================
# 修改为你实际的路径 (相对 scripts/ 目录)
SEGMENT_CSV = "../run/segments_index.csv"
AUDIO_DIR = "../run/participant_wavs"
OUT_EMB_PT = "../run/wavlm_large_embeddings.pt"

MODEL_NAME = "microsoft/wavlm-large"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ===========================
#      LOAD MODEL
# ===========================
print("== Loading WavLM-Large Model ==")
feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()

target_sr = feature_extractor.sampling_rate  # 通常 16000

# ===========================
#      LOAD SEGMENT CSV
# ===========================
print("\n== Loading segment CSV ==")
df = pd.read_csv(SEGMENT_CSV)

embeddings = []
labels = []
subsets = []
segment_ids = []
participants = []

audio_cache = {}

# ===========================
#      PROCESS EACH SEGMENT
# ===========================
print("\n== Extracting embeddings ==")
for idx, row in tqdm(df.iterrows(), total=len(df)):
    participant = row["participant"]
    start = row["start"]
    stop = row["stop"]
    label = row["target"]
    subset = row["subset"]
    seg_id = row["segment_id"]

    # ==== 构造音频路径 ====
    audio_filename = f"{participant}_participant.wav"
    audio_path = os.path.join(AUDIO_DIR, audio_filename)

    # ==== 加载音频（带缓存）====
    if audio_path not in audio_cache:
        waveform, sr = torchaudio.load(audio_path)

        # 转 mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # 重采样到 16000Hz
        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(sr, target_sr)
            waveform = resampler(waveform)

        audio_cache[audio_path] = waveform
    else:
        waveform = audio_cache[audio_path]

    # ==== 根据开始/结束时间切片 ====
    start_sample = int(start * target_sr)
    stop_sample = int(stop * target_sr)
    segment_wave = waveform[:, start_sample:stop_sample]

    # ==== 送入 WavLM 模型 ====
    inputs = feature_extractor(
        segment_wave.squeeze().numpy(),
        sampling_rate=target_sr,
        return_tensors="pt",
        padding=True
    )
    for k in inputs:
        inputs[k] = inputs[k].to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        hidden_states = outputs.last_hidden_state  # (1, T, hidden)
        emb = hidden_states.mean(dim=1)            # mean pooling → (1, hidden)

    # 保存结果
    embeddings.append(emb.cpu())
    labels.append(label)
    subsets.append(subset)
    segment_ids.append(seg_id)
    participants.append(participant)

# ===========================
#      SAVE ALL EMBEDDINGS
# ===========================
print("\n== Saving embeddings to PT file ==")

embeddings = torch.cat(embeddings, dim=0)
labels = torch.tensor(labels, dtype=torch.float32)
meta = {
    "subset": subsets,
    "segment_id": segment_ids,
    "participant": participants,
}

torch.save(
    {"embeddings": embeddings,
     "labels": labels,
     "meta": meta},
    OUT_EMB_PT
)

print("Done. Saved:", OUT_EMB_PT)


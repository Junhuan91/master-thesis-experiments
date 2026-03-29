#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import pandas as pd
import torch
import torchaudio
#import wandb
from tqdm import tqdm
from transformers import AutoFeatureExtractor, AutoModel

# ===== 配置 =====
SEGMENT_CSV = "../run/segments_index.csv"  # 你已有的那个csv
AUDIO_DIR = "../run/participant_wavs"               # 存放 185 个参与者音频的文件夹
OUT_EMB_PT = "audeering_embeddings.pt"       # 输出的 embedding 文件（torch保存）
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"

# ===== 加载模型 =====
feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()

target_sr = feature_extractor.sampling_rate  # 通常为16000

# ===== 读取切片信息 =====
df = pd.read_csv(SEGMENT_CSV)

# 可选：按subset过滤，如果只想先算train+dev
# df = df[df["subset"].isin(["train", "dev", "test"])]

embeddings = []
labels = []
subsets = []
segment_ids = []
participants = []

# 为了少重复读同一个wav，可以加个缓存
audio_cache = {}

for idx, row in tqdm(df.iterrows(), total=len(df)):
    participant = row["participant"]
    start = row["start"]
    stop = row["stop"]
    subset = row["subset"]
    label = row["target"]
    seg_id = row["segment_id"]

    # 构造音频路径（根据你自己的命名规则改）
    # 例： "300_P.wav" 或 "300_participant.wav"
    # 假设 csv 里的 participant 就是 "300"
    audio_filename = f"{participant}_participant.wav"   # 如果你是 "id_participant.wav" 就改成 f"{participant}_participant.wav"
    audio_path = os.path.join(AUDIO_DIR, audio_filename)

    if audio_path not in audio_cache:
        waveform, sr = torchaudio.load(audio_path)
        # 转 mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        # 重采样
        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
            waveform = resampler(waveform)
        audio_cache[audio_path] = waveform
    else:
        waveform = audio_cache[audio_path]

    # 根据 start/stop 切片（单位: 秒）
    start_sample = int(start * target_sr)
    stop_sample = int(stop * target_sr)
    segment_wave = waveform[:, start_sample:stop_sample]  # shape: (1, T)

    # 万一片段超过模型允许的长度，可以适当截断（通常30s没问题）
    # if segment_wave.shape[1] > max_len_samples:
    #     segment_wave = segment_wave[:, :max_len_samples]

    # ===== 输入模型 =====
    inputs = feature_extractor(
        segment_wave.squeeze(0).numpy(),
        sampling_rate=target_sr,
        return_tensors="pt",
        padding=True
    )

    with torch.no_grad():
        for k in inputs:
            inputs[k] = inputs[k].to(DEVICE)
        outputs = model(**inputs)
        # last_hidden_state: (batch, seq_len, hidden_size)
        hidden_states = outputs.last_hidden_state  # (1, T, H)

        # 简单 mean pooling
        emb = hidden_states.mean(dim=1)  # (1, H)

    embeddings.append(emb.cpu())
    labels.append(label)
    subsets.append(subset)
    segment_ids.append(seg_id)
    participants.append(participant)

# 拼成一个tensor
embeddings = torch.cat(embeddings, dim=0)  # (N_segments, H)
labels = torch.tensor(labels, dtype=torch.float32)
meta = {
    "subset": subsets,
    "segment_id": segment_ids,
    "participant": participants,
}

torch.save(
    {
        "embeddings": embeddings,
        "labels": labels,
        "meta": meta,
    },
    OUT_EMB_PT,
)

print("Done. Saved to", OUT_EMB_PT)


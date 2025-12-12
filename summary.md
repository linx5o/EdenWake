# Wakeword Pipeline: Sampling → Dataset → Training → Export

## 1) Voice Sampling (positives)
- Script: `data/elevenlab_gen`
- Action: Generate “Hi Vesta” samples via ElevenLabs TTS (12 voices × 5 samples = 60 MP3s).
- Output: `data/elevenlabs/*.mp3`

## 2) MP3 → WAV
- Script: `data/convert_to_wav.py`
- Action: Convert all MP3s to 16 kHz mono WAV.
- Output: `data/elevenlabs_wav/*.wav`
- ffmpeg: Expected at `C:\ffmpeg\bin\ffmpeg.exe` / `ffprobe.exe`; override with `FFMPEG_BINARY`/`FFPROBE_BINARY` if different.

## 3) Augmentation (positives)
- Script: `data/augment.py`
- Transforms per file: pitch ±2 semitones, speed 1.1/0.9, white noise, 60 Hz hum, gain ±3 dB, time shift ±50 ms, plus original.
- Counts: 60 originals → 600 augmented + 60 originals = 660 total.
- Output: `data/elevenlabs_aug/*_{orig|pitch_up|pitch_down|speed_fast|speed_slow|noise_white|noise_hum|gain_up|gain_down|shift_left|shift_right}.wav`

## 4) Negative samples
- Script: `data/prepare_negative.py`
- Source: Google Speech Commands (`C:\Users\edenz\Downloads\speech_commands_v0.02`), excluding classes similar to “hi/hey”.
- Selection: 3,000 random negatives at 16 kHz.
- Output: `data/google_negative/*.wav`

## 5) Dataset assembly
- Script: `data/prepare_dataset.2.py`
- Inputs: positives from `data/elevenlabs_aug`, negatives from `data/google_negative`.
- Processing: load WAV → enforce 1 s at 16 kHz (pad/trim) → MFCC (40 coeffs) → per-sample z-normalize.
- Outputs: `X_2.npy` (shape `(3660, 101, 40)`), `y_2.npy` (660 positives, 3000 negatives).

## 6) Training (CRNN: CNN + BiGRU)
- Script: `train_wakeword_2.py`
- Model: Conv2D(32) → BN → MaxPool → Conv2D(64) → BN → MaxPool → TimeDistributed(Flatten) → BiGRU(64) → Dense(64) → Dropout → Sigmoid.
- Class weights: computed to balance classes (≈ {0: 0.61, 1: 2.75} for current split).
- Split: 80/20 train/val with RNG seed 42.
- Training: up to 30 epochs, batch size 32, callbacks = EarlyStopping(patience 5, monitor `val_auc`), ReduceLROnPlateau, ModelCheckpoint → `wakeword_model_2.h5`.
- Run: `.\wakeword_env\Scripts\python.exe train_wakeword_2.py`

## 7) Export to ONNX (if needed)
- Convert Keras to SavedModel, then ONNX (opset 13) with `tf2onnx`.
- Output: `wakeword_model_2.onnx`

## 8) Inference (runtime)
- Script: `test_wakeword` (uses `onnxruntime` + `sounddevice` + `librosa`) to stream audio, extract MFCC, and score with the ONNX model.

## Quick reproduce checklist
1. Generate or reuse positives (`data/elevenlab_gen`), then convert to WAV.
2. Run `data/augment.py`.
3. Prepare negatives (`data/prepare_negative.py`).
4. Build dataset (`data/prepare_dataset.2.py`).
5. Train (`train_wakeword_2.py`) → `wakeword_model_2.h5`.
6. (Optional) Export ONNX with `tf2onnx`.

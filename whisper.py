#!/usr/bin/env python3
"""
Whisper Live Captions (OpenVINO GenAI) — Streaming-friendly, readable version

핵심 아이디어
- 마이크 입력을 RingBuffer에 계속 쌓는다.
- 매 hop(예: 1.0s)마다 최근 window(예: 12s) 오디오를 Whisper에 넣어 "임시 자막"을 갱신한다.
- 중복 출력 방지를 위해:
  1) 누적(stable) 텍스트와 새 결과(new_text)의 겹치는 prefix/suffix를 찾아서 append
  2) 화면 출력은 "한 줄을 계속 갱신"하는 방식으로 보여준다.
- 작은 목소리 대응: Light AGC(조심스런 증폭)
- 무음일 때 과도한 추론 방지: Soft VAD(무음이면 hop을 늘림) — 하지만 완전 skip은 하지 않음.

Usage:
  python whisper_live.py
  python whisper_live.py --device CPU
  python whisper_live.py --lang en
  python whisper_live.py --mic 2
  python whisper_live.py --window 12 --hop 1.0
"""

from __future__ import annotations

import sys
import time
import argparse
import threading
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import sounddevice as sd
import openvino_genai


# =========================
# Defaults
# =========================
SAMPLE_RATE = 16000

MODEL_NAME = "whisper-large-v3-turbo-fp16-ov"
MODEL_PATH = f"models/{MODEL_NAME}"
CACHE_DIR = f"{MODEL_PATH}/cache"


# =========================
# Small utilities
# =========================
def safe_rms(x: np.ndarray) -> float:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.sqrt(np.mean(x * x) + 1e-12))

def clamp_audio(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    np.clip(x, -1.0, 1.0, out=x)
    return x

def list_input_devices() -> None:
    print("\n[Microphone devices]")
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if d.get("max_input_channels", 0) > 0:
            marker = " ★" if i == sd.default.device[0] else ""
            print(f"  [{i}] {d['name']} (ch={d['max_input_channels']}){marker}")
    print()

def spinner(msg: str, stop: threading.Event) -> None:
    chars = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    i = 0
    t0 = time.time()
    while not stop.is_set():
        elapsed = int(time.time() - t0)
        mins, secs = divmod(elapsed, 60)
        ts = f"{mins}m {secs:02d}s" if mins else f"{secs}s"
        print(f"\r  {chars[i % len(chars)]} {msg} ({ts})", end="", flush=True)
        i += 1
        time.sleep(0.12)
    print("\r" + " " * 100 + "\r", end="", flush=True)

def agc_boost(audio: np.ndarray, target_rms: float, max_gain: float) -> np.ndarray:
    """
    Light AGC:
    - 조용할 때만 target_rms까지 키움 (증폭만, 감쇠는 하지 않음)
    - 증폭 상한(max_gain)으로 노이즈 폭주 방지
    """
    a = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    cur = safe_rms(a)
    if cur <= 1e-8:
        return a
    gain = target_rms / cur
    if gain <= 1.0:
        return a
    gain = min(gain, max_gain)
    return clamp_audio(a * gain)

def find_overlap_words(left_words: list[str], right_words: list[str], max_k: int) -> int:
    """
    left_words의 suffix와 right_words의 prefix가 겹치는 최대 길이 k를 찾는다.
    """
    best = 0
    for k in range(1, max_k + 1):
        if left_words[-k:] == right_words[:k]:
            best = k
    return best

def dedupe_append(prev_full: str, new_text: str, max_tail_words: int = 24) -> str:
    """
    슬라이딩 윈도우에서 생기는 반복을 줄이기 위한 매우 단순한 텍스트 결합:
    - prev_full의 마지막 tail과 new_text의 앞부분(prefix)이 겹치면 그 겹치는 부분을 제거하고 append.
    """
    new_text = (new_text or "").strip()
    if not new_text:
        return (prev_full or "").strip()

    prev_full = (prev_full or "").strip()
    if not prev_full:
        return new_text

    prev_words = prev_full.split()
    new_words = new_text.split()

    tail = prev_words[-max_tail_words:]
    max_k = min(len(tail), len(new_words))
    k = find_overlap_words(tail, new_words, max_k)

    append_words = new_words[k:]
    if not append_words:
        return prev_full

    return prev_full + " " + " ".join(append_words)


# =========================
# RingBuffer (audio)
# =========================
class RingBuffer:
    def __init__(self, capacity_samples: int):
        self.capacity = int(capacity_samples)
        self.buf = np.zeros(self.capacity, dtype=np.float32)
        self.write_idx = 0
        self.filled = 0
        self.lock = threading.Lock()

    def push(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        n = x.size
        if n <= 0:
            return

        with self.lock:
            if n >= self.capacity:
                self.buf[:] = x[-self.capacity:]
                self.write_idx = 0
                self.filled = self.capacity
                return

            end = self.write_idx + n
            if end <= self.capacity:
                self.buf[self.write_idx:end] = x
            else:
                k = self.capacity - self.write_idx
                self.buf[self.write_idx:] = x[:k]
                self.buf[:end - self.capacity] = x[k:]
            self.write_idx = end % self.capacity
            self.filled = min(self.capacity, self.filled + n)

    def get_last(self, n: int) -> np.ndarray:
        n = int(n)
        with self.lock:
            n = min(n, self.filled)
            if n <= 0:
                return np.zeros(0, dtype=np.float32)

            start = (self.write_idx - n) % self.capacity
            if start < self.write_idx:
                return self.buf[start:self.write_idx].copy()
            return np.concatenate([self.buf[start:], self.buf[:self.write_idx]]).copy()


# =========================
# CLI
# =========================
def parse_args():
    p = argparse.ArgumentParser(description="Whisper live captions (streaming)")
    p.add_argument("--device", default="NPU", choices=["NPU", "CPU", "GPU"], help="Inference device")
    p.add_argument("--lang", default="ko", help="Language code: ko, en, ja, ...")
    p.add_argument("--mic", type=int, default=None, help="Microphone device index")

    # streaming
    p.add_argument("--window", type=float, default=12.0, help="Seconds per inference window")
    p.add_argument("--hop", type=float, default=1.0, help="Seconds between updates")

    # AGC
    p.add_argument("--agc_target_rms", type=float, default=0.04, help="AGC target RMS")
    p.add_argument("--agc_max_gain", type=float, default=6.0, help="AGC max gain")

    # Soft VAD
    p.add_argument("--calib_sec", type=float, default=2.0, help="Seconds to measure ambient noise")
    p.add_argument("--vad_mult", type=float, default=3.0, help="voice_th = noise_rms * vad_mult")
    p.add_argument("--idle_hop_mult", type=float, default=2.5, help="If silent, hop *= idle_hop_mult")

    # decoding
    p.add_argument("--temperature", type=float, default=0.0, help="Lower => less auto-completion")
    return p.parse_args()


# =========================
# UI helpers (single-line updating)
# =========================
def print_status_line(text: str) -> None:
    """
    콘솔 한 줄을 계속 갱신하는 방식(진짜 자막처럼 보이게).
    - 너무 길면 잘림.
    """
    width = 140  # 콘솔 폭에 맞춰 조절
    s = text.replace("\n", " ")
    if len(s) > width:
        s = "… " + s[-(width - 2):]
    sys.stdout.write("\r" + s.ljust(width))
    sys.stdout.flush()

def print_newline() -> None:
    sys.stdout.write("\n")
    sys.stdout.flush()


# =========================
# Main
# =========================
def load_pipeline(device: str) -> openvino_genai.WhisperPipeline:
    cache_dir = Path(CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if device == "NPU":
        blobs = list(cache_dir.glob("*.blob"))
        if blobs:
            print(f"✓ Cached NPU blobs found ({len(blobs)}) → fast load expected")
        else:
            print("=" * 60)
            print("⚠ NPU 첫 실행은 컴파일 때문에 오래 걸릴 수 있음.")
            print("   빠른 테스트는: --device CPU")
            print("=" * 60)

    stop = threading.Event()
    t = threading.Thread(target=spinner, args=(f"Loading model on {device}", stop), daemon=True)
    t.start()

    t0 = time.time()
    try:
        pipe = openvino_genai.WhisperPipeline(MODEL_PATH, device, CACHE_DIR=str(cache_dir))
    except Exception:
        pipe = openvino_genai.WhisperPipeline(MODEL_PATH, device)

    stop.set()
    t.join()
    print(f"✓ Model loaded in {time.time() - t0:.1f}s")
    return pipe

def build_config(pipe: openvino_genai.WhisperPipeline, language_token: str, temperature: float):
    cfg = pipe.get_generation_config()
    cfg.language = language_token
    cfg.task = "transcribe"
    cfg.return_timestamps = False
    cfg.max_new_tokens = 256

    # OpenVINO GenAI 버전에 따라 지원 여부가 다를 수 있음.
    # 지원하면 자동완성/헛소리 감소에 도움.
    if hasattr(cfg, "temperature"):
        cfg.temperature = float(temperature)
    return cfg

def calibrate_noise(rb: RingBuffer, seconds: float) -> float:
    """
    초기 ambient noise RMS 측정 (완벽한 VAD가 아니라 '대충 임계값' 잡는 용도)
    """
    if seconds <= 0:
        return 1e-4

    deadline = time.time() + seconds
    noise = 0.0
    print(f"  ▶ 주변 소음 측정 중... ({seconds:.1f}s)")
    while time.time() < deadline:
        time.sleep(0.05)
        a = rb.get_last(int(0.5 * SAMPLE_RATE))
        if a.size:
            noise = max(noise, safe_rms(a))
    noise = max(noise, 1e-4)
    print(f"  ✓ noise_rms ~= {noise:.6f}")
    return noise

def main():
    args = parse_args()
    device = args.device.upper()
    lang_tok = f"<|{args.lang}|>"

    list_input_devices()
    if args.mic is not None:
        sd.default.device[0] = args.mic
    else:
        sd.default.device[0] = 2
    mic = sd.query_devices(sd.default.device[0])
    print(f"  ► 사용 마이크: [{sd.default.device[0]}] {mic['name']}\n")

    pipe = load_pipeline(device)
    config = build_config(pipe, lang_tok, args.temperature)

    # streaming parameters
    window_samples = int(float(args.window) * SAMPLE_RATE)
    rb = RingBuffer(capacity_samples=int((float(args.window) + 2.0) * SAMPLE_RATE))

    # audio callback: push to ring buffer
    def audio_cb(indata, frames, time_info, status):
        if status:
            # underrun/overrun - not fatal
            pass
        rb.push(indata[:, 0].astype(np.float32, copy=False))

    print("=" * 60)
    print(" 🎤 Live captions (Ctrl+C to stop)")
    print(f"    Device   : {device}")
    print(f"    Lang     : {lang_tok}")
    print(f"    Window   : {args.window:.1f}s")
    print(f"    Hop      : {args.hop:.2f}s")
    print("=" * 60)
    print()

    transcript = ""          # stable-ish accumulated text (dedupe 기반)
    last_show = ""           # 화면에 마지막으로 보여준 텍스트(한 줄 UI)
    step = 0

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=audio_cb,
        device=sd.default.device[0],
        blocksize=0,
    ):
        # VAD threshold init
        noise_rms = calibrate_noise(rb, float(args.calib_sec))
        voice_th = noise_rms * float(args.vad_mult)

        try:
            while True:
                # 충분히 쌓일 때까지 대기
                audio = rb.get_last(window_samples)
                if audio.size < int(0.6 * window_samples):
                    time.sleep(0.05)
                    continue

                step += 1

                # 최근 1초 에너지로 "지금 말하는 중인가" 판정(soft)
                seg = rb.get_last(int(1.0 * SAMPLE_RATE))
                seg_rms = safe_rms(seg) if seg.size else 0.0

                # noise floor를 아주 천천히 따라가게 (환경 바뀔 때를 대비)
                if seg_rms < voice_th:
                    noise_rms = max(1e-4, 0.98 * noise_rms + 0.02 * seg_rms)
                    voice_th = noise_rms * float(args.vad_mult)

                silent = seg_rms < voice_th
                eff_hop = float(args.hop) * (float(args.idle_hop_mult) if silent else 1.0)

                # AGC
                audio = agc_boost(audio, float(args.agc_target_rms), float(args.agc_max_gain))

                # inference
                t0 = time.time()
                try:
                    result = pipe.generate(audio.tolist(), config)
                    text = str(result).strip()
                except Exception as e:
                    print_newline()
                    print(f"[error] {e}", file=sys.stderr)
                    time.sleep(eff_hop)
                    continue
                dt = time.time() - t0

                # 무음 + 빈 텍스트면 그냥 상태표시만
                if silent and not text:
                    print_status_line(f"(idle) rms={seg_rms:.4f} th={voice_th:.4f}")
                    time.sleep(eff_hop)
                    continue

                # 누적 텍스트 갱신(dedupe)
                new_transcript = dedupe_append(transcript, text)

                # 화면 표시는 "한 줄"로 계속 갱신: 마지막 부분만 보여주기
                if new_transcript != transcript:
                    transcript = new_transcript

                # 표시용: 너무 길면 tail만 보여줌
                show = transcript
                if show != last_show:
                    print_status_line(show)
                    last_show = show

                # 디버깅 정보가 필요하면 아래 한 줄만 켜서 확인
                # print_status_line(f"{show}   ({dt:.2f}s, rms={seg_rms:.4f})")

                time.sleep(eff_hop)

        except KeyboardInterrupt:
            print_newline()
            print("=" * 60)
            print("📝 Final transcript:")
            print(transcript.strip())
            print("=" * 60)


if __name__ == "__main__":
    main()
from __future__ import annotations

import time

import numpy as np

from ..audio.agc import apply_light_agc
from ..audio.ring_buffer import RingBuffer
from ..audio.system_audio import list_output_devices, open_loopback_stream
from ..audio.vad import VoiceActivityDetector
from ..config import AppConfig
from ..stt.glossary import apply_glossary
from ..stt.stabilizer import Stabilizer
from ..stt.whisper_ov import WhisperOV
from ..ui.rich_live import CaptionLiveView


def run_live_system(config: AppConfig, device_index: int | None = None, list_devices: bool = False) -> None:
    if list_devices:
        for dev in list_output_devices():
            print(f"[{dev['index']}] {dev['name']} (ch={dev['channels']})")
        return

    sample_rate = config.audio.sample_rate
    blocksize = int(sample_rate * 0.2)
    window_samples = int(sample_rate * config.audio.window_sec)
    ring = RingBuffer(capacity_samples=window_samples * 2)
    vad = VoiceActivityDetector(silence_flush_sec=config.audio.silence_flush_sec)
    stabilizer = Stabilizer(config.stabilizer.history_size, config.stabilizer.min_agree)
    stt = WhisperOV(str(config.model_path), config.device, str(config.cache_dir))

    def callback(indata, frames, stream_time, status):
        del frames, stream_time, status
        if indata.ndim == 1:
            mono = np.asarray(indata, dtype=np.float32)
        else:
            mono = np.asarray(indata.mean(axis=1), dtype=np.float32)
        ring.push(mono)
        vad.update(mono)

    try:
        stream = open_loopback_stream(callback, sample_rate, blocksize, device_index)
    except Exception as exc:
        print("WASAPI loopback unavailable.")
        print("Install VB-CABLE/virtual audio cable and pass its device index.")
        raise RuntimeError("Could not open system loopback stream") from exc

    with stream, CaptionLiveView() as live:
        while True:
            time.sleep(config.audio.hop_sec)
            audio = ring.get_last(window_samples)
            if audio.size < blocksize:
                continue
            boosted = apply_light_agc(audio, config.audio.agc_target_rms, config.audio.agc_max_gain)
            result = stt.transcribe(boosted, config.decode)
            text = apply_glossary(result.text, config.glossary)
            stable, unstable = stabilizer.update(text)
            if vad.should_flush():
                stable, unstable = stabilizer.flush()
            live.update("live-system", stable, unstable)

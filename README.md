# Whisper Caption (Intel NPU + OpenVINO GenAI)

Local caption/transcript tool with four modes:

1. `live-mic`: real-time captions from **microphone input**.
2. `live-system`: real-time captions from **Windows system audio input** (WASAPI loopback).
3. `youtube-url`: offline transcript from YouTube URL.
4. `file`: offline transcript from **local media file** (mp4, mp3, mkv, wav, …).

## Features

- Rich stable UI region (`rich.Live`) with **Stable** and **Unstable** text panes.
- Light AGC for quiet speech.
- Prefix-agreement stabilizer over sliding windows to reduce random auto-completion.
- VAD-triggered endpoint flush (silence commits unstable text).
- Glossary post-processing (Korean output with English technical terms).
- Modular structure with separate audio / STT / modes / UI packages.

## Windows 11 setup

```powershell
cd whisper_caption
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Model

Put your OpenVINO Whisper model under:

```text
models/whisper-large-v3-turbo-fp16-ov
```

(Override with `--model-path` / `--cache-dir`.)

### Optional tools

- `yt-dlp` (required for `youtube-url`).
- `ffmpeg` **required** for `file` mode (mp4/mp3/… → wav 변환). `youtube-url`에서도 강력 권장.

## Usage

`live-mic`와 `live-system`은 본질적으로 같은 기능입니다.
둘 다 **실시간 캡션** 모드이며, 차이는 오디오 입력 소스만 다릅니다.

- `live-mic`: 마이크 입력
- `live-system`: 시스템 출력(스피커) 루프백 입력

### Real-time captions (mic / system)

```powershell
# 마이크 입력 실시간 캡션
python whisper_live.py live-mic --device NPU --lang ko

# 시스템 오디오 실시간 캡션
python whisper_live.py live-system --device NPU --lang ko
```

장치 선택:

```powershell
# 입력 장치 목록 확인
python whisper_live.py live-mic --list-devices
python whisper_live.py live-system --list-devices

# 특정 장치 인덱스 지정
python whisper_live.py live-mic --mic-index 2
python whisper_live.py live-system --device-index 5
```

Notes:
- On Windows, `live-system` uses WASAPI loopback.
- If your output device does not expose loopback, install virtual cable (e.g. VB-CABLE) and choose that device.

### YouTube URL transcript

```powershell
python whisper_live.py youtube-url "https://www.youtube.com/watch?v=..." --lang ko
```

Output path:

```text
outputs/<video_id>/transcript.txt
outputs/<video_id>/transcript.srt
```

### Local file transcript (mp4, mp3, wav, …)

```powershell
# mp4 영상 파일 전사
python whisper_live.py file "C:\Videos\lecture.mp4" --lang ko

# mp3 오디오 파일 전사
python whisper_live.py file .\podcast.mp3 --lang en

# 출력 디렉토리 지정
python whisper_live.py file .\meeting.mp4 --lang ko --output-dir .\my_output
```

Output path:

```text
outputs/<filename_stem>/transcript.txt
outputs/<filename_stem>/transcript.srt
```

지원 확장자: `.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`, `.flv`, `.mp3`, `.m4a`, `.aac`, `.ogg`, `.flac`, `.wav`, `.wma`, `.opus`

> `ffmpeg`가 설치되어 있으면 사실상 모든 오디오/비디오 포맷을 처리할 수 있습니다.

`transcript.srt`를 영상 플레이어(VLC, PotPlayer 등)에서 자막으로 열면 시간 동기화된 자막으로 볼 수 있습니다.

## Option reference

아래 옵션은 실제 CLI(`whisper_live.py`) 기준입니다.

### Common options (all modes)

| Option | Default | Description |
|---|---|---|
| `--model-path` | `models/whisper-large-v3-turbo-fp16-ov` | OpenVINO Whisper 모델 디렉토리 경로 |
| `--cache-dir` | `models/whisper-large-v3-turbo-fp16-ov/cache` | 모델 캐시 디렉토리 경로 |
| `--device` | `NPU` | 추론 디바이스 (`NPU`, `CPU`, `GPU`) |
| `--lang` | `ko` | 디코딩 언어 (`ko`, `en`, `ja`, `auto` 등) |
| `--temperature` | `0.0` | 디코딩 샘플링 온도 (높을수록 다양성 증가) |
| `--max-new-tokens` | `128` | 한 번 생성 시 최대 토큰 수 |

### Mode-specific options

#### `live-mic`

| Option | Default | Description |
|---|---|---|
| `--list-devices` | `False` | 입력 장치 목록 출력 후 선택 참고 |
| `--mic-index` | `None` | 사용할 마이크 장치 인덱스 |

#### `live-system`

| Option | Default | Description |
|---|---|---|
| `--list-devices` | `False` | 루프백 가능한 출력 장치 목록 출력 |
| `--device-index` | `None` | 사용할 시스템 오디오 장치 인덱스 |

#### `youtube-url`

| Option | Default | Description |
|---|---|---|
| `url` | (required) | YouTube 영상 URL |
| `--glossary` | `None` | 용어집 JSON 경로 |
| `--translate-to` | `None` | 전사 후 대상 언어로 번역 텍스트 저장 (예: `ko`) |

#### `file`

| Option | Default | Description |
|---|---|---|
| `path` | (required) | 로컬 미디어 파일 경로 (mp4, mp3, wav, …) |
| `--glossary` | `None` | 용어집 JSON 경로 |
| `--translate-to` | `None` | 전사 후 대상 언어로 번역 텍스트 저장 (예: `ko`) |
| `--output-dir` | `None` | 출력 디렉토리 직접 지정 (기본: `outputs/<파일명>/`) |

## Practical examples (자주 쓰는 옵션만)

```powershell
# 1) 한국어 실시간 캡션 (NPU, 마이크)
python whisper_live.py live-mic --device NPU --lang ko

# 2) 장치 목록 보고 특정 마이크 선택
python whisper_live.py live-mic --list-devices
python whisper_live.py live-mic --mic-index 2 --lang ko

# 3) 시스템 소리 자막 (강의/영상 소리 캡처)
python whisper_live.py live-system --device NPU --lang ko

# 4) YouTube 자동 전사 (한국어)
python whisper_live.py youtube-url "https://www.youtube.com/watch?v=khsuntl5tH8" --lang ko

# 5) 영어 전사 + 용어집 적용
python whisper_live.py youtube-url "<url>" --lang en --glossary .\my_glossary.json

# 6) 영어 전사 + 한국어 번역 저장
python whisper_live.py youtube-url "<url>" --lang en --translate-to ko

# 7) 로컬 mp4 파일 한국어 전사
python whisper_live.py file .\lecture.mp4 --lang ko

# 8) 로컬 파일 영어 전사 + 한국어 번역
python whisper_live.py file .\talk.mp4 --lang en --translate-to ko

# 9) 출력 디렉토리 지정
python whisper_live.py file .\meeting.mp4 --lang ko --output-dir .\meeting_output
```

`--translate-to ko`를 쓰면 아래 파일이 함께 생성됩니다.

```text
outputs/<video_id>/transcript.ko.txt
outputs/<video_id>/transcript.ko.srt
```

## Translation pipeline

`youtube-url` 또는 `file` 모드에서 `--translate-to`를 지정하면 원문 전사 파일(`transcript.txt`)과 함께
번역 파일(`transcript.<lang>.txt`)을 추가로 저장합니다.

## Pipeline details

아래 내용은 현재 구현 코드 기준 실제 동작입니다.

### 1) Live pipeline (`live-mic`, `live-system`)

1. 오디오 입력 콜백이 0.2초 블록 단위로 샘플을 받습니다.
2. 샘플은 `RingBuffer`에 누적되고, 동시에 VAD(`VoiceActivityDetector`)가 음성/무음을 추적합니다.
3. 메인 루프는 `hop_sec`(기본 1.0s)마다 최근 `window_sec`(기본 12.0s) 오디오를 꺼냅니다.
4. 꺼낸 윈도우에 light AGC를 적용한 뒤 Whisper(OpenVINO)로 전사합니다.
5. 전사 결과에 glossary 치환을 적용합니다.
6. `Stabilizer`가 최근 가설들을 비교해 공통 prefix를 `Stable`, 나머지를 `Unstable`로 분리합니다.
7. 일정 시간 무음(`silence_flush_sec`, 기본 1.2s)이면 `flush()`로 unstable을 stable에 커밋합니다.

#### Live에서 overlap이 생기는 이유

- 루프마다 **최근 12초 윈도우**를 다시 전사하기 때문에, 인접 루프 결과는 시간 구간이 겹칩니다.
- 이 중복은 실시간 노이즈를 줄이기 위해 `Stabilizer`가 "여러 번 반복해서 같은 prefix가 나오면 확정"하는 방식으로 완화합니다.

#### Stabilizer 동작 요약

- 기본값: `history_size=6`, `min_agree=3`
- 최근 3개 가설의 토큰 Longest Common Prefix(LCP)를 계산합니다.
- 이전 stable보다 더 긴 prefix가 합의되면 stable을 확장합니다.
- 현재 가설에서 stable 이후 suffix는 unstable로 유지합니다.

### 2) Offline pipeline (`youtube-url`, `file`)

`youtube-url`과 `file` 모드는 동일한 오프라인 전사 파이프라인(`_offline_common.run_offline_pipeline`)을 공유합니다.
차이는 오디오 소스 획득 방법뿐입니다.

- `youtube-url`: `yt-dlp`로 오디오 다운로드 → 파이프라인
- `file`: 로컬 파일 경로를 직접 전달 → 파이프라인

공통 파이프라인 동작:

1. 필요 시 `ffmpeg`로 16kHz mono WAV로 변환합니다.
2. 오디오를 30초 단위 chunk로 나누어 순차 전사합니다.
3. 각 chunk 결과에 glossary를 적용합니다.
4. Whisper timestamp chunk(`start_ts`, `end_ts`)를 모아 `transcript.srt`를 저장합니다.
5. chunk 텍스트들을 `merge_text_chunks()`로 이어 붙여 `transcript.txt`를 저장합니다.
6. `--translate-to`가 있으면 chunk/segment 번역을 수행하여 `transcript.<lang>.txt`, `transcript.<lang>.srt`를 저장합니다.

#### `merge_text_chunks()` overlap merge 규칙

- 텍스트를 공백 정규화한 뒤 순서대로 병합합니다.
- 이전 chunk의 끝 단어열과 현재 chunk의 시작 단어열을 비교해 최대 12토큰까지 겹침을 찾습니다.
- 가장 긴 겹침(`k`)을 찾으면 현재 chunk에서 앞 `k`토큰을 제거하고 이어 붙입니다.
- 이렇게 Whisper chunk 경계에서 생기는 중복 구문을 줄입니다.

### 3) Translation (`--translate-to`)

- 현재 구현은 `deep-translator`의 `GoogleTranslator`를 사용합니다.
- source는 `--lang`, target은 `--translate-to` 기준으로 언어 코드를 정규화해 사용합니다.
- 각 chunk 번역은 최대 3회 재시도하며 실패 시 에러를 반환합니다.
- 원문 파일은 항상 저장되고, 번역 옵션이 있을 때만 번역 파일이 추가 저장됩니다.

### 4) Output files

- `youtube-url`: `outputs/<video_id>/transcript.txt`, `transcript.srt`
- `file`: `outputs/<filename_stem>/transcript.txt`, `transcript.srt` (또는 `--output-dir`로 지정)
- 번역 전사(옵션): `transcript.<lang>.txt`
- 번역 자막(옵션): `transcript.<lang>.srt`

### 5) 영상과 자막 동기 재생 방법

- VLC/PotPlayer에서 영상 파일을 열고 `transcript.srt`(또는 `transcript.ko.srt`)를 자막으로 불러오면 됩니다.
- 동일 폴더에 영상 파일과 자막 파일을 두고 파일명을 맞추면 자동 로드되는 플레이어도 많습니다.

## Directory layout

```text
whisper_caption/
  whisper_caption/
    __init__.py
    cli.py
    config.py
    audio/
    stt/
    modes/
    ui/
  whisper_live.py
  README.md
  requirements.txt
```

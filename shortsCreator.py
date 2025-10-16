"""
youtube_shorts_generator.py

Скрипт генерирует короткие вертикальные видео (YouTube Shorts) из фоновогo видеоряда в папке `videos`,
использует локальную GPT-OSS (через HTTP API http://localhost:1234/v1/chat/completions) для генерации текста,
синтезирует речь через edge-tts и добавляет субтитры поверх видеоряда.

Требования:
  - Python 3.8+
  - moviepy
  - requests
  - numpy
  - pillow
  - imageio-ffmpeg
  - edge-tts

Установка зависимостей:
  pip install moviepy requests numpy pillow imageio-ffmpeg edge-tts

Пример использования:
  python youtube_shorts_generator.py --prompt "Идея для короткого видео про полезные привычки" --out out.mp4
"""

import argparse
import os
import random
from typing import List
import numpy as np
import requests
from moviepy import (AudioFileClip, CompositeVideoClip, TextClip,
                            VideoFileClip, concatenate_videoclips, concatenate_audioclips)
import asyncio
import edge_tts
import wave
import json
from vosk import Model, KaldiRecognizer

# ---------------------- Настройки ----------------------
LOCAL_GPT_API_URL = "http://localhost:1234/v1/chat/completions"
VIDEOS_DIR = "videos"
TARGET_WIDTH = 1080  # ширина для 9:16 short (1080x1920)
TARGET_HEIGHT = 1920
MAX_DURATION_SECONDS = 120
# -------------------------------------------------------

def local_gpt_generate(prompt: str, max_tokens: int = 300) -> str:
    """Генерирует текст с локальной GPT-OSS по API."""
    try:
        payload = {
            "model": "openai/gpt-oss-20b",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant for generating YouTube Shorts narration in Russian."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.8,
            "max_tokens": max_tokens,
            "stream": False
        }
        resp = requests.post(LOCAL_GPT_API_URL, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"GPT API error: {e}")
        return "Вот короткий мотивационный текст: Делай сегодня то, что другие откладывают на завтра."

def tts_save_edge(text: str, out_path: str, voice: str = "ru-RU-DariyaNeural") -> None:
    """Сохраняет аудио через edge-tts (MP3)."""
    async def _run():
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(out_path)
    asyncio.run(_run())
    if not os.path.exists(out_path):
        raise RuntimeError(f"TTS audio не был создан: {out_path}")

def pick_background_video(videos_dir: str, target_duration: float) -> VideoFileClip:
    files = [os.path.join(videos_dir, f) for f in os.listdir(videos_dir)
             if os.path.splitext(f.lower())[1] in (".mp4", ".mov", ".mkv", ".webm")]
    if not files:
        raise FileNotFoundError(f"Нет видео в папке {videos_dir}")
    chosen = random.choice(files)
    clip = VideoFileClip(chosen)
    clip = fit_clip_to_vertical(clip, TARGET_WIDTH, TARGET_HEIGHT)
    if clip.duration < target_duration:
        loops = int(np.ceil(target_duration / clip.duration))
        clip = concatenate_videoclips([clip]*loops).subclipped(0, target_duration)
    else:
        clip = clip.subclipped(0, target_duration)
    return clip

def fit_clip_to_vertical(clip: VideoFileClip, w: int, h: int) -> VideoFileClip:
    scale = max(w / clip.w, h / clip.h)
    new_w, new_h = int(clip.w * scale), int(clip.h * scale)
    clip_resized = clip.resized((new_w, new_h))
    x_center = new_w // 2
    y_center = new_h // 2
    x1 = max(0, x_center - w // 2)
    y1 = max(0, y_center - h // 2)
    return clip_resized.cropped(x1=x1, y1=y1, x2=x1 + w, y2=y1 + h)

def generate_srt_from_audio(audio_path: str) -> list:
    """
    Возвращает список субтитров с таймингами для CompositeVideoClip
    с использованием Vosk (офлайн ASR)
    """
    # путь к модели Vosk для русского (скачать заранее, например "model")
    model_path = "stt_model/vosk-model-small-ru-0.22"
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Модель Vosk не найдена: {model_path}. Скачайте её с https://alphacephei.com/vosk/models"
        )

    model = Model(model_path)
    wf = wave.open(audio_path, "rb")
    rec = KaldiRecognizer(model, wf.getframerate())
    rec.SetWords(True)

    words = []
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            res = json.loads(rec.Result())
            if "result" in res:
                words.extend(res["result"])

    final_res = json.loads(rec.FinalResult())
    if "result" in final_res:
        words.extend(final_res["result"])

    # формируем субтитры по одному слову
    subtitles = []
    for w in words:
        subtitles.append({"start": w["start"], "end": w["end"], "text": w["word"]})

    return subtitles

def create_subtitle_clips(subtitles, w, h) -> List[TextClip]:
    clips = []
    for sub in subtitles:
        fontsize = int(w / 10)
        txtclip = (TextClip('font.otf', sub["text"], None, fontsize, method="caption", size=(int(w*0.8), int(h)), color='white',
                            stroke_color='black', stroke_width=3, vertical_align='center', text_align='center', margin=(50, 50)) 
                   .with_start(sub['start']) 
                   .with_duration(sub['end'] - sub['start']))
        clips.append(txtclip)
    return clips

def assemble_short(prompt: str, out_path: str, temp_dir: str = "temp") -> None:
    os.makedirs(temp_dir, exist_ok=True)

    print("Generating text with local GPT-OSS API...")
    text = local_gpt_generate(prompt)
    print("Generated text:\n", text)

    print("Synthesizing speech (edge-tts)...")
    audio_path = os.path.join(temp_dir, "speech.mp3")
    tts_save_edge(text, audio_path)
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-i", "temp/speech.mp3", "temp/speech.wav"])
    audio = AudioFileClip("temp/speech.wav")

    duration = min(audio.duration, MAX_DURATION_SECONDS)
    if audio.duration < duration:
        audio = concatenate_audioclips([audio]*int(np.ceil(duration/audio.duration))).subclipped(0, duration)
    print(f"Audio duration: {duration:.2f}s")

    print("Picking background video...")
    bg = pick_background_video(VIDEOS_DIR, duration)

    chunks = generate_srt_from_audio("temp/speech.wav")
    subs = create_subtitle_clips(chunks, TARGET_WIDTH, TARGET_HEIGHT)

    video_with_subs = CompositeVideoClip([bg, *subs]).with_duration(duration)

    print(f"Writing final video to {out_path} ...")
    video_with_subs.write_videofile(out_path, fps=30, codec="libx264", audio="temp/speech.wav", threads=4, preset='medium')
    print("Done.")

def main():
    parser = argparse.ArgumentParser(description="Генератор YouTube Shorts с GPT-OSS и edge-tts")
    parser.add_argument("--prompt", type=str, required=True, help="Промпт для GPT-OSS")
    parser.add_argument("--out", type=str, default="short.mp4", help="Имя выходного файла")
    parser.add_argument("--temp", type=str, default="temp", help="Папка для временных файлов")
    args = parser.parse_args()
    assemble_short(args.prompt, args.out, args.temp)

if __name__ == "__main__":
    main()

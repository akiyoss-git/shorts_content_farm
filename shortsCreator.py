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
import json
from typing import List
import numpy as np
import requests
from moviepy import (AudioFileClip, CompositeVideoClip, TextClip,
                            VideoFileClip, concatenate_videoclips, concatenate_audioclips)
import wave
import json
from vosk import Model, KaldiRecognizer
from gradio_client import Client, handle_file


# ---------------------- Настройки ----------------------
LOCAL_GPT_API_URL = "http://localhost:1234/v1/chat/completions"
VIDEOS_DIR = "videos"
TARGET_WIDTH = 1080  # ширина для 9:16 short (1080x1920)
TARGET_HEIGHT = 1920
MAX_DURATION_SECONDS = 120
# -------------------------------------------------------

def local_gpt_generate(prompt: str, max_tokens: int = 3000) -> str:
    """Генерирует текст с локальной GPT-OSS по API."""
    upd_prompt = f"Create a reddit post that MUST be titled {prompt}. DOES NOT INCLUDE TITLE. YOU MUST RESPONSE ONLY POST."
    print(upd_prompt)
    try:
        payload = {
            "model": "openai/gpt-oss-20b",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant for generating Reddit posts in English. Post MUST be less than 300 words."},
                {"role": "user", "content": upd_prompt}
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
        raise ValueError(e)
    
def local_gpt_generate_system_info(prompt: str, max_tokens: int = 3000) -> str:
    """Генерирует системный текст с локальной GPT-OSS по API."""
    try:
        payload = {
            "model": "openai/gpt-oss-20b",
            "messages": [
                {"role": "system", "content": "I will send you a story. You MUST responce with information : Gender of voiceover (male or female), story name, short description, 3 hashtags. Information MUST be json that i can use in code. Information MUST NOT BE MARKDOWN."},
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
        raise ValueError(e)

# --- заменённый участок ---
def tts_save_fish(text: str, gender: str = "male"):
    if gender != "male" and gender != "female":
        raise FileNotFoundError(f"Нет подходящего голоса")
    client = Client("http://127.0.0.1:7860/")
    result = client.predict(
			text,
            reference_id="Hello!!",
            reference_audio=handle_file(f'./voices/{gender}.mp3'),
			max_new_tokens=0,
			chunk_length=300,
			top_p=0.8,
			repetition_penalty=1.1,
			temperature=0.8,
			seed=0,
			use_memory_cache="on",
			api_name="/partial"
	)
    if result[1] is not None:
        raise SystemError("TTS set something wrong")
    return result[0]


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
    model_path = "stt_model/vosk-model-small-en-us-0.15"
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
        # TODO сделать текст центрированным
        txtclip = (TextClip('font.otf', sub["text"], None, fontsize, method="caption", size=(int(w), int(h)), color='white',
                            stroke_color='black', stroke_width=3, vertical_align='center', text_align='center') 
                   .with_start(sub['start']) 
                   .with_duration(sub['end'] - sub['start']))
        clips.append(txtclip)
    return clips

def assemble_short(prompt: str, temp_dir: str = "temp") -> None:
    os.makedirs(temp_dir, exist_ok=True)
    print(prompt)
    print("Generating text with local GPT-OSS API...")
    text = local_gpt_generate(prompt)
    # text = "I’m not sure if this is the right place, but I’ve hit a wall and need someone who actually cares."
    print("Generated text:\n", text)
    system_info = None
    tries = 0
    while(system_info is None):
        try:
            print("Decoding system info, try " + str(tries))
            res = local_gpt_generate_system_info(text)
            system_info_temp = json.loads(res)
            # checking keys
            print(system_info_temp['gender'])
            print(system_info_temp['story_name'])
            print(system_info_temp['short_description'])
            print(system_info_temp['hashtags'])
        except json.decoder.JSONDecodeError:
            tries = tries + 1
            print("Invalid json:", res)
        except KeyError:
            print("Invalid keys:", res)
            tries = tries + 1
        else:
            system_info = system_info_temp
    print("System info\n", system_info)

    print("Synthesizing speech (Fish-Speech)...")
    temp_audio = tts_save_fish(text, system_info['gender'])
    audio = AudioFileClip(temp_audio)

    duration = min(audio.duration, MAX_DURATION_SECONDS)
    if audio.duration < duration:
        audio = concatenate_audioclips([audio]*int(np.ceil(duration/audio.duration))).subclipped(0, duration)
    print(f"Audio duration: {duration:.2f}s")

    print("Picking background video...")
    bg = pick_background_video(VIDEOS_DIR, duration)

    chunks = generate_srt_from_audio(temp_audio)
    subs = create_subtitle_clips(chunks, TARGET_WIDTH, TARGET_HEIGHT)

    video_with_subs = CompositeVideoClip([bg, *subs]).with_duration(duration)
    story_name = system_info['story_name'].replace(" ", "_").replace(":", "")
    story_path = f"./out/{system_info['gender']}/{story_name}"
    os.mkdir(f"{story_path}")
    out_path = f"{story_path}/{story_name}.mp4"
    out_path_sys = f"{story_path}/{story_name}.txt"
    print(f"Writing final video to {out_path} ...")
    video_with_subs.write_videofile(out_path, fps=30, codec="libx264", audio=temp_audio, threads=4, preset='medium')

    # import unicodedata
    with open(out_path_sys, "w") as file:
        try:
            file.write(f"Name: {system_info['story_name']}\n")
            file.write(f"Description: {system_info['short_description']}\n")
            file.write(f"Hashtags: {' '.join(system_info['hashtags'])}")
        except UnicodeDecodeError:
            print('КАКАЯ ТО ХУЙНЯ, ПОЕБАТЬ')
        except UnicodeEncodeError:
            print('КАКАЯ ТО ХУЙНЯ, ПОЕБАТЬ')
    print(f"System info saved at {out_path_sys}")
    print("Done.")

def main():
    parser = argparse.ArgumentParser(description="Генератор YouTube Shorts с GPT-OSS и edge-tts")
    parser.add_argument("--prompt", type=str, required=True, help="Промпт для GPT-OSS")
    parser.add_argument("--out", type=str, default="short.mp4", help="Имя выходного файла")
    parser.add_argument("--temp", type=str, default="temp", help="Папка для временных файлов")
    args = parser.parse_args()
    print("ARGS", args.prompt)
    assemble_short(args.prompt, args.temp)

if __name__ == "__main__":
    main()

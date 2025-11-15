import requests

def tts_save_fish(text: str, out_path: str, speaker: str = "ru_dariya", speed: float = 1.0):
    try:
        url = "http://localhost:8080/tts"
        payload = {"text": text, "speaker": speaker, "speed": speed, "format": "wav"}
        print("⏳ Отправка текста в Fish-Speech...")
        resp = requests.post(url, json=payload, timeout=300)
        resp.raise_for_status()

        content_type = resp.headers.get("Content-Type", "")
        if "application/json" in content_type:
            import base64
            audio_bytes = base64.b64decode(resp.json()["audio"])
        else:
            audio_bytes = resp.content

        with open(out_path, "wb") as f:
            f.write(audio_bytes)

        print(f"✅ Аудио сохранено: {out_path}")
    except Exception as e:
        print(f"Fish-Speech API error: {e}")
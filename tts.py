from gradio_client import Client, handle_file

def tts_save_fish(text: str, out_path: str, speaker: str = "ru_dariya", speed: float = 1.0):
    # try:
    #     url = "http://localhost:8080/tts"
    #     payload = {"text": text, "speaker": speaker, "speed": speed, "format": "wav"}
    #     print("⏳ Отправка текста в Fish-Speech...")
    #     resp = requests.post(url, json=payload, timeout=300)
    #     resp.raise_for_status()

    #     content_type = resp.headers.get("Content-Type", "")
    #     if "application/json" in content_type:
    #         import base64
    #         audio_bytes = base64.b64decode(resp.json()["audio"])
    #     else:
    #         audio_bytes = resp.content

    #     with open(out_path, "wb") as f:
    #         f.write(audio_bytes)

    #     print(f"✅ Аудио сохранено: {out_path}")
    # except Exception as e:
    #     print(f"Fish-Speech API error: {e}")
    client = Client("http://127.0.0.1:7860/")
    result = client.predict(
			text,
            reference_id="Hello!!",
            reference_audio=handle_file('./temp/speech.wav'),
			max_new_tokens=0,
			chunk_length=300,
			top_p=0.8,
			repetition_penalty=1.1,
			temperature=0.8,
			seed=0,
			use_memory_cache="on",
			api_name="/partial"
	)
    
    # multilingual_model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    # wav = multilingual_model.generate(text, language_id="ru")
    print(result)

tts_save_fish('I’m not sure if this is the right place, but I’ve hit a wall and need someone who actually cares.', 'out.wav')
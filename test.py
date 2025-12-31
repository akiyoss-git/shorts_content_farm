import argparse

def main():
    parser = argparse.ArgumentParser(description="Генератор YouTube Shorts с GPT-OSS и edge-tts")
    parser.add_argument("--prompt", type=str, required=True, help="Промпт для GPT-OSS")
    args = parser.parse_args()
    print(args.prompt)

if __name__ == "__main__":
    main()

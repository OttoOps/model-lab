import urllib.request
import json
import time
import sys


def main():
    base_url = "http://127.0.0.1:8080"
    model = "google/gemma-4-26b-a4b"

    # 1) Try loading model
    print(f"Loading model {model}...")
    load_url = f"{base_url}/models/load"
    try:
        body = json.dumps({"model": model}).encode()
        r = urllib.request.Request(
            load_url, data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(r, timeout=60) as resp:
            print(f"Load response status: {resp.status}")
    except Exception as e:
        print(f"Load request warning/error: {e}")

    # 2) Poll chat completions until it succeeds
    print("Polling chat completions endpoint...")
    chat_url = f"{base_url}/v1/chat/completions"
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        try:
            body = json.dumps(
                {
                    "model": model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                }
            ).encode()
            r = urllib.request.Request(
                chat_url, data=body, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(r, timeout=30) as resp:
                if resp.status == 200:
                    print("Model is ready!")
                    print(resp.read().decode())
                    return
        except Exception as e:
            print(f"Poll attempt failed: {e}")
        time.sleep(5)
    print("Timeout waiting for model load.")


if __name__ == "__main__":
    main()

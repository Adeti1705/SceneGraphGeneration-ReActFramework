#!/usr/bin/env python3
import os
import sys
import time
import requests
from openai import OpenAI

api_key = (
    os.environ.get("NVIDIA_API_KEY")
    or os.environ.get("NVIDIA_NIM_API")
    or os.environ.get("NVIDIA_API_KEYS")
)
if api_key and "," in api_key:
    api_key = api_key.split(",")[0].strip()

if not api_key:
    print("Error: NVIDIA_API_KEY environment variable is not set!")
    sys.exit(1)

print(f"Pinging NVIDIA NIM with model 'meta/muse-glimmer-30b'...")

client = OpenAI(
  base_url = "https://integrate.api.nvidia.com/v1",
  api_key = api_key,
)

completion = client.chat.completions.create(
  model="meta/muse-glimmer-30b",
  messages=[{"role":"user","content":"Which number is larger, 9.11 or 9.8?"}],
  temperature=1,
  top_p=0.95,
  max_tokens=8192,
  stream=False
)

print(completion.choices[0].message.content)
# url = "https://integrate.api.nvidia.com/v1/chat/completions"
# headers = {
#     "Authorization": f"Bearer {api_key}",
#     "Content-Type": "application/json",
# }
# payload = {
#     "model": "meta/muse-glimmer-30b",
#     "messages": [{"role": "user", "content": "Reply with one word: ping"}],
#     "max_tokens": 10,
#     "temperature": 0,
# }

# print(f"Pinging NVIDIA NIM: {url} (model: meta/muse-glimmer-30b)...")
# t0 = time.time()
# try:
#     resp = requests.post(url, headers=headers, json=payload, timeout=20)
#     elapsed = time.time() - t0
#     print(f"Status Code : {resp.status_code} ({elapsed:.2f}s)")
#     if resp.status_code == 200:
#         print("Success! Model response:", resp.json()["choices"][0]["message"]["content"].strip())
#     else:
#         print("Server error response:", resp.text)
# except requests.exceptions.Timeout:
#     print(f"FAILED: Connection timed out (>20s). The model container is unresponsive.")
# except Exception as e:
#     print(f"FAILED ({type(e).__name__}): {e}")


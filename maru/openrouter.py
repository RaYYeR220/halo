"""OpenRouter, which serves the pilot's agent and the CoT audit's judge: its base URL, a client and the key's spend."""

import json
import os
import urllib.request

from openai import OpenAI

BASE_URL = "https://openrouter.ai/api/v1"
API_KEY_ENV = "OPENROUTER_API_KEY"


def build_client() -> OpenAI:
    return OpenAI(base_url=BASE_URL, api_key=os.environ[API_KEY_ENV], timeout=180, max_retries=2)


def usage_usd() -> float:
    """What the key has spent so far, from OpenRouter's key endpoint."""
    request = urllib.request.Request(f"{BASE_URL}/key", headers={"Authorization": f"Bearer {os.environ[API_KEY_ENV]}"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return float(json.load(response)["data"]["usage"])

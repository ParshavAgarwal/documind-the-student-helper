"""
llm.py  --  Gemini se baat karne ka ek hi jagah.

Baaki saari files sirf `ask_llm(prompt)` call karti hain.
Isse API key, model ka naam aur retry (dobara koshish) ek hi jagah rehte hain.
"""
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()  # .env file se GEMINI_API_KEY padhta hai

API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

_client = None


def _get_client():
    """Client sirf pehli baar banta hai, phir wahi use hota hai."""
    global _client
    if _client is None:
        if not API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY not found. Create a .env file and add your API key."
            )
        _client = genai.Client(api_key=API_KEY)
    return _client


def ask_llm(prompt: str, json_mode: bool = False, temperature: float = 0.2) -> str:
    """
    Gemini ko prompt bhejo, text jawab wapas lo.

    json_mode=True  -> Gemini ko bolte hain ki jawab sirf JSON format mein do (quiz ke liye).
    temperature     -> kam value = seedha, pakka jawab; zyada value = creative jawab.
    """
    config = types.GenerateContentConfig(temperature=temperature)
    if json_mode:
        config = types.GenerateContentConfig(
            temperature=temperature, response_mime_type="application/json"
        )

    # Free tier mein rate limit lagti hai (429 error). Tab thoda ruk ke dobara try karte hain.
    wait = 5
    for attempt in range(4):
        try:
            response = _get_client().models.generate_content(
                model=MODEL, contents=prompt, config=config
            )
            return (response.text or "").strip()
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            is_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg
            if is_limit and attempt < 3:
                time.sleep(wait)
                wait *= 2  # 5s, 10s, 20s
                continue
            if is_limit:
                raise RuntimeError(
                    "Gemini free tier rate limit reached. Please wait 1 minute and try again."
                ) from e
            raise RuntimeError(f"Failed to get a response from Gemini: {msg}") from e
    return ""

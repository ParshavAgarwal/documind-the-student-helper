"""
audio.py  --  Jawab ya topic ko audio mein badalna.

Do step:
  1. Gemini teacher jaisi simple script likhta hai (bolne ke liye, bullet points nahi)
  2. edge-tts us script ko MP3 awaaz mein badalta hai (fail ho to gTTS backup)
"""
import asyncio
import io
import re
import tempfile
from pathlib import Path

from core import llm, vectorstore

VOICES = {
    "English": "en-IN-NeerjaNeural",
    "Hindi": "hi-IN-SwaraNeural",
}
GTTS_LANG = {"English": "en", "Hindi": "hi"}


def script_from_text(text: str, language: str = "English") -> str:
    """Kisi bhi text (jaise chat ka jawab) ko bolne layak simple script banao."""
    return _write_script(text, language)


def script_from_topic(topic: str, files: list[str] | None, language: str = "English") -> str:
    """Topic ke baare mein documents se dhoondho, phir uski script banao."""
    chunks = vectorstore.search(topic, files=files, k=5)
    if not chunks:
        return ""
    material = "\n\n".join(c["text"] for c in chunks)
    return _write_script(f"Topic: {topic}\n\n{material}", language)


def _write_script(material: str, language: str) -> str:
    prompt = (
        f"Explain the material below in {language} in simple words like a teacher talking to a friend.\n"
        "Rules: 150-200 words. No bullet points, headings, stars (*), hashes (#), or emojis. "
        "Only clear spoken sentences, based strictly on the material.\n"
        + ("Write in Devanagari (हिन्दी) script.\n" if language == "Hindi" else "")
        + f"\nMaterial:\n{material}"
    )
    script = llm.ask_llm(prompt, temperature=0.4)
    return re.sub(r"[*#_`]", "", script).strip()  # bachi-khuchi markdown hata do


def text_to_mp3(text: str, language: str = "English") -> bytes:
    """Script -> MP3 bytes. Pehle edge-tts, na chale to gTTS."""
    try:
        return _edge_tts(text, VOICES[language])
    except Exception:  # noqa: BLE001  (internet / service issue)
        return _gtts(text, GTTS_LANG[language])


def _edge_tts(text, voice) -> bytes:
    import edge_tts

    async def run(path):
        await edge_tts.Communicate(text, voice).save(path)

    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "out.mp3")
        asyncio.run(run(path))
        return Path(path).read_bytes()


def _gtts(text, lang) -> bytes:
    from gtts import gTTS

    buffer = io.BytesIO()
    gTTS(text=text, lang=lang).write_to_fp(buffer)
    return buffer.getvalue()

"""
study.py  --  Padhai ke extra features: summary, suggested questions, quiz.
"""
import json
import math
import random

from core import llm, vectorstore

MAX_GROUPS = 8  # summary ke liye max itne Gemini calls (free tier bachane ke liye)


# ---------------------------------------------------------------- SUMMARY

def summarize(source: str) -> str:
    """
    Poori file ka saar -- "map-reduce" tareeke se:
      MAP    : chunks ke groups banao, har group ka chhota saar likhwao
      REDUCE : un saaron ko jodke ek final summary + key points banao
    (Lambi file ek saath prompt mein nahi jaa sakti, isliye ye tareeka.)
    """
    chunks = vectorstore.get_chunks(source)
    if not chunks:
        return "No text found in this file."

    # Group size aisa rakho ki groups MAX_GROUPS se zyada na hon
    group_size = max(15, math.ceil(len(chunks) / MAX_GROUPS))
    groups = [chunks[i:i + group_size] for i in range(0, len(chunks), group_size)]

    # MAP: har group ka mini-summary
    mini_summaries = []
    for g in groups:
        text = "\n\n".join(c["text"] for c in g)
        mini_summaries.append(
            llm.ask_llm(f"Summarize this text in 5-6 lines in simple English, based only on the text:\n\n{text}")
        )

    # REDUCE: sab mini-summaries ko jodo
    joined = "\n\n".join(mini_summaries)
    return llm.ask_llm(
        "Below are summaries of sections from a document. Combine them into one final output in simple English:\n"
        "### Summary\n(8-10 lines in simple, clear English)\n\n"
        "### Key Points\n(6-8 bullet points)\n\n"
        f"{joined}"
    )


# ---------------------------------------------------------------- SUGGESTED QUESTIONS

def suggest_questions(sources: list[str], n: int = 5) -> list[str]:
    """Upload ke baad AI khud sawaal suggest karta hai (kuch chunks padh ke)."""
    chunks = _sample_chunks(sources, 8)
    if not chunks:
        return []
    text = "\n\n".join(c["text"] for c in chunks)
    raw = llm.ask_llm(
        f"Below are excerpts from documents. Write {n} good questions a student might ask about them.\n"
        'Return only a JSON list, for example: ["question 1", "question 2"]\n'
        "Keep the questions short and in simple English.\n\n" + text,
        json_mode=True,
        temperature=0.5,
    )
    try:
        questions = _parse_json(raw)
        return [str(q) for q in questions][:n]
    except Exception:  # noqa: BLE001
        return []  # suggestions optional hain, fail ho to chup-chap chhod do


# ---------------------------------------------------------------- QUIZ

def make_quiz(sources: list[str], n: int = 5) -> list[dict]:
    """
    Documents se n MCQ banao.
    Wapas: [{"question": "...", "options": ["A","B","C","D"], "answer": 2, "explanation": "..."}]
    answer = sahi option ka index (0 se shuru).
    """
    chunks = _sample_chunks(sources, 10)
    if not chunks:
        raise ValueError("No text found to generate a quiz.")
    text = "\n\n".join(c["text"] for c in chunks)

    prompt = (
        f"Create {n} multiple-choice questions from the text below (for exam preparation) in simple English.\n"
        "Each question must have exactly 4 options, with only one correct answer.\n"
        "Return only a JSON list in this format:\n"
        '[{"question": "...", "options": ["...", "...", "...", "..."], '
        '"answer": 0, "explanation": "..."}]\n'
        '"answer" is the index of the correct option (0 to 3).\n\n' + text
    )
    raw = llm.ask_llm(prompt, json_mode=True, temperature=0.4)
    items = _parse_json(raw)

    quiz = []
    for q in items:  # galat format wale sawaal hata do
        if (
            isinstance(q, dict)
            and len(q.get("options", [])) == 4
            and isinstance(q.get("answer"), int)
            and 0 <= q["answer"] <= 3
        ):
            quiz.append(q)
    if not quiz:
        raise ValueError("Could not generate the quiz in the expected format. Please try again.")
    return quiz[:n]


# ---------------------------------------------------------------- HELPERS

def _sample_chunks(sources, count):
    """Chuni hui files se count chunks uthao, poore document mein failaa ke."""
    all_chunks = []
    for s in sources:
        all_chunks += vectorstore.get_chunks(s)
    if len(all_chunks) <= count:
        return all_chunks
    # random sample, par document ke order mein wapas
    picked = sorted(random.sample(range(len(all_chunks)), count))
    return [all_chunks[i] for i in picked]


def _parse_json(raw: str):
    """Gemini kabhi-kabhi ```json ... ``` laga deta hai, use hata ke JSON padho."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[4:] if raw.lower().startswith("json") else raw
    return json.loads(raw.strip())

"""
rag.py  --  Sawaal ka jawab dena (RAG ka main kaam).

RAG = Retrieval Augmented Generation
  Retrieval  -> documents se relevant chunks dhoondho   (vectorstore.search)
  Generation -> Gemini ko sirf wahi chunks dekar jawab likhwao (llm.ask_llm)
"""
from core import llm, vectorstore

# Jab jawab documents mein na ho, model ko yahi line bolni hai
NOT_FOUND = "This answer was not found in the provided documents."

PROMPT = """You are DocuMind, a helpful study assistant.
Below in "Context" are excerpts from the uploaded documents. Answer the question based only on that Context.

Rules:
1. Do not add anything from outside the Context. If the answer is not in the Context, reply with this exact line: "{not_found}"
2. Give the answer in simple, clear English, like a teacher explaining to a student.
3. Only if the user asks the question in Hinglish, reply in Hinglish; otherwise, always reply in simple English.
4. Use short bullet points if helpful.

{history}Context:
{context}

Question: {question}

Answer:"""


def answer_question(question: str, files: list[str] | None = None, history: list[dict] | None = None) -> dict:
    """
    question : user ka sawaal
    files    : kin files mein dhoondhna hai (None = sab)
    history  : pichli baat-cheet, taaki "isko aur simple batao" jaise follow-up samajh aayein

    Wapas: {"answer": "...", "sources": [{"source": "x.pdf", "page": 3}, ...], "chunks": [...]}
    """
    # Step 1: Retrieval -- sawaal se milte 5 chunks
    chunks = vectorstore.search(question, files=files, k=5)
    if not chunks:
        return {"answer": NOT_FOUND, "sources": [], "chunks": []}

    # Step 2: Prompt banao -- chunks ko "Context" bana ke
    context = "\n\n".join(
        f"[{c['source']}" + (f", page {c['page']}" if c["page"] else "") + f"]\n{c['text']}"
        for c in chunks
    )
    prompt = PROMPT.format(
        not_found=NOT_FOUND,
        history=_format_history(history),
        context=context,
        question=question,
    )

    # Step 3: Generation -- Gemini jawab likhta hai
    answer = llm.ask_llm(prompt)

    # Agar model ne bola "nahi mila", to sources dikhana bekaar hai
    if answer.startswith(NOT_FOUND):
        return {"answer": NOT_FOUND, "sources": [], "chunks": chunks}

    return {"answer": answer, "sources": _unique_sources(chunks), "chunks": chunks}


def _unique_sources(chunks):
    """Same file + page do baar na dikhe."""
    seen, result = set(), []
    for c in chunks:
        key = (c["source"], c["page"])
        if key not in seen:
            seen.add(key)
            result.append({"source": c["source"], "page": c["page"]})
    return result


def _format_history(history):
    """Pichli 3 Q&A ko prompt ke liye text banao."""
    if not history:
        return ""
    lines = []
    for m in history[-6:]:
        who = "User" if m["role"] == "user" else "DocuMind"
        lines.append(f"{who}: {m['content'][:500]}")
    return "Previous conversation:\n" + "\n".join(lines) + "\n\n"


def format_source(s: dict) -> str:
    """Source ko ek line mein likho: 'notes.pdf (page 3)'."""
    return f"{s['source']} (page {s['page']})" if s["page"] else s["source"]

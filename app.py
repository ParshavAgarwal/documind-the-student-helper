"""
app.py  --  DocuMind ka Streamlit UI.

Streamlit ka ek simple niyam: kisi bhi button/click par ye poori file upar se neeche
dobara chalti hai. Isliye jo cheez yaad rakhni ho (chat, summary, quiz) wo
`st.session_state` mein rakhte hain.

Asli kaam core/ folder ke functions karte hain; yahan sirf buttons aur dikhava hai.
"""
import uuid

import streamlit as st

from core import audio, llm, loader, rag, study, vectorstore

st.set_page_config(page_title="DocuMind", page_icon="📚", layout="wide")

# ---------------------------------------------------------------- SETUP

if not llm.API_KEY:
    st.error("GEMINI_API_KEY not found. Copy `.env.example` as `.env` and add your API key.")
    st.stop()

# session_state mein pehli baar khaali cheezein bana do
for key, default in {
    "messages": [],      # chat history
    "suggestions": [],   # suggested questions
    "summaries": {},     # {file naam: summary}
    "quiz": [],          # quiz ke sawaal
    "quiz_id": 0,        # har naye quiz ka alag number
    "audio": {},         # {key: (mp3 bytes, script)}
}.items():
    st.session_state.setdefault(key, default)

if "collection_name" not in st.session_state:
    st.session_state["collection_name"] = f"documind_{uuid.uuid4().hex}"
vectorstore.set_collection(st.session_state["collection_name"])


# ---------------------------------------------------------------- SIDEBAR

st.sidebar.title("📚 DocuMind")
st.sidebar.caption("Ask questions about your documents. Answers come only from them, with sources.")

uploaded = st.sidebar.file_uploader(
    "Upload files", type=["pdf", "docx", "txt"], accept_multiple_files=True
)

if st.sidebar.button("📥 Index files", disabled=not uploaded, type="primary"):
    new_files = []
    progress = st.sidebar.progress(0.0)
    with st.spinner("Reading documents... (first run downloads the embedding model, which may take a moment)"):
        for i, f in enumerate(uploaded):
            try:
                pages = loader.load_file(f.name, f.getvalue())
                if not pages:
                    st.sidebar.warning(f"{f.name}: no text found (this may be a scanned PDF).")
                else:
                    n = vectorstore.add_document(pages)
                    st.sidebar.success(f"{f.name}: {n} chunks ✅")
                    new_files.append(f.name)
            except Exception as e:  # noqa: BLE001
                st.sidebar.error(f"{f.name}: {e}")
            progress.progress((i + 1) / len(uploaded))

    # Naye documents ke liye sawaal suggest karo (fail ho to koi baat nahi)
    if new_files:
        with st.spinner("Generating suggested questions..."):
            try:
                st.session_state.suggestions = study.suggest_questions(new_files)
            except Exception:  # noqa: BLE001
                st.session_state.suggestions = []

docs = vectorstore.list_documents()

# Document filter
selected = st.sidebar.multiselect(
    "🔎 Which files should be searched?", docs, default=docs,
    help="If none are selected, all files will be used.",
)
files = selected or None  # None = sab files

audio_lang = st.sidebar.selectbox("🔊 Audio language", ["English", "Hindi"])

if st.session_state.messages:
    chat_text = "\n\n".join(
        f"{'You' if m['role'] == 'user' else 'DocuMind'}: {m['content']}"
        for m in st.session_state.messages
    )
    st.sidebar.download_button("⬇️ Download chat", chat_text, file_name="documind_chat.txt")

if docs and st.sidebar.button("🗑️ Clear all documents"):
    vectorstore.clear_all()
    for key in ["messages", "suggestions", "quiz"]:
        st.session_state[key] = []
    st.session_state.summaries = {}
    st.rerun()

st.sidebar.info("⚠️ Google may use data from the Gemini free tier. Do not upload private documents.")


# ---------------------------------------------------------------- CHAT KA HELPER

def show_message(i: int, m: dict):
    """Ek chat message dikhao. Assistant ke jawab ke neeche sources aur 🔊 button."""
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] != "assistant" or not m.get("sources"):
            return

        st.caption("📌 Sources: " + "  •  ".join(rag.format_source(s) for s in m["sources"]))
        with st.expander("View source text used for this answer"):
            for c in m["chunks"]:
                st.markdown(f"**{rag.format_source(c)}**")
                st.text(c["text"])

        audio_key = f"msg{i}_{audio_lang}"
        if st.button("🔊 Listen to this answer", key=f"listen_{i}"):
            with st.spinner("Generating audio..."):
                try:
                    script = audio.script_from_text(m["content"], audio_lang)
                    st.session_state.audio[audio_key] = (audio.text_to_mp3(script, audio_lang), script)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not generate audio: {e}")
        if audio_key in st.session_state.audio:
            st.audio(
                st.session_state.audio[audio_key][0],
                format="audio/mp3",
                alt="Audio narration of this answer",
            )


# ---------------------------------------------------------------- TABS

tab_chat, tab_summary, tab_quiz, tab_audio = st.tabs(["💬 Chat", "📝 Summary", "🧠 Quiz", "🎧 Audio"])

# ---- Tab 1: Chat ----
with tab_chat:
    if not docs:
        st.info("👈 First upload files from the sidebar and click **Index files**.")

    for i, m in enumerate(st.session_state.messages):
        show_message(i, m)

    # Suggested questions -- click karne par wo sawaal pooch liya jaata hai
    clicked = None
    if st.session_state.suggestions and docs:
        st.caption("💡 Suggested questions:")
        for j, q in enumerate(st.session_state.suggestions):
            if st.button(q, key=f"sugg_{j}"):
                clicked = q

    question = st.chat_input("Ask something about your documents...", disabled=not docs) or clicked

    if question:
        history = st.session_state.messages[-6:]  # pichli baat-cheet, follow-up ke liye
        st.session_state.messages.append({"role": "user", "content": question})
        show_message(len(st.session_state.messages) - 1, st.session_state.messages[-1])

        with st.spinner("Searching documents..."):
            try:
                result = rag.answer_question(question, files=files, history=history)
                reply = {"role": "assistant", "content": result["answer"],
                         "sources": result["sources"], "chunks": result["chunks"]}
            except Exception as e:  # noqa: BLE001
                reply = {"role": "assistant", "content": f"⚠️ {e}"}
        st.session_state.messages.append(reply)
        show_message(len(st.session_state.messages) - 1, reply)

# ---- Tab 2: Summary ----
with tab_summary:
    if not docs:
        st.info("Please index your documents first.")
    else:
        doc = st.selectbox("Which file do you want to summarize?", docs)
        if st.button("📝 Generate summary"):
            with st.spinner("Reading document... (this may take 1–2 minutes for long files)"):
                try:
                    st.session_state.summaries[doc] = study.summarize(doc)
                except Exception as e:  # noqa: BLE001
                    st.error(str(e))
        if doc in st.session_state.summaries:  # ek baar bana to save rehta hai (API bachti hai)
            st.markdown(st.session_state.summaries[doc])

# ---- Tab 3: Quiz ----
with tab_quiz:
    if not docs:
        st.info("Please index your documents first.")
    else:
        n_questions = st.slider("Number of questions", 3, 10, 5)
        if st.button("🧠 Generate quiz"):
            with st.spinner("Generating questions..."):
                try:
                    st.session_state.quiz = study.make_quiz(files or docs, n_questions)
                    st.session_state.quiz_id += 1
                except Exception as e:  # noqa: BLE001
                    st.error(str(e))

        quiz = st.session_state.quiz
        if quiz:
            qid = st.session_state.quiz_id
            with st.form(f"quiz_form_{qid}"):
                picked = [
                    st.radio(f"Q{i + 1}. {q['question']}", q["options"], index=None, key=f"quiz{qid}_{i}")
                    for i, q in enumerate(quiz)
                ]
                submitted = st.form_submit_button("✅ Submit")

            if submitted:
                score = 0
                for i, q in enumerate(quiz):
                    correct = q["options"][q["answer"]]
                    if picked[i] == correct:
                        score += 1
                        st.success(f"Q{i + 1}: Correct ✅")
                    else:
                        st.error(f"Q{i + 1}: Incorrect ❌ — correct answer: **{correct}**")
                    if q.get("explanation"):
                        st.caption(q["explanation"])
                st.subheader(f"Score: {score} / {len(quiz)}")

# ---- Tab 4: Audio ----
with tab_audio:
    if not docs:
        st.info("Please index your documents first.")
    else:
        st.write("Enter a topic, and I will read your documents and explain it in simple words.")
        topic = st.text_input("Topic", placeholder="e.g., photosynthesis, Newton's laws...")
        if st.button("🎧 Generate audio") and topic:
            with st.spinner("Writing script and generating audio..."):
                try:
                    script = audio.script_from_topic(topic, files, audio_lang)
                    if not script:
                        st.warning("Nothing found in the documents about this topic.")
                    else:
                        st.session_state.audio["topic"] = (audio.text_to_mp3(script, audio_lang), script)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not generate audio: {e}")
        if "topic" in st.session_state.audio:
            mp3, script = st.session_state.audio["topic"]
            st.audio(mp3, format="audio/mp3", alt="Audio explanation of the selected topic")
            with st.expander("View script"):
                st.write(script)

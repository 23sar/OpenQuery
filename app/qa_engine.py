"""Question-answering engine using Gemini LLM with file context, multi-turn memory, multilingual Q&A, citations, and streaming."""

import re
import google.generativeai as genai
from google.api_core import retry
from typing import List, Dict, Tuple, Optional, Iterator


GEMINI_MODELS = ("gemini-3.6-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite")

_FOLLOWUP_RE = re.compile(
    r"\b(it|its|that|this|these|those|they|them|their|he|she|more|elaborate|above|previous|same)\b",
    re.IGNORECASE,
)

LANGUAGE_NAMES = {
    "en-in": "English",
    "en-us": "English",
    "en-gb": "English",
    "en": "English",
    "hi": "Hindi",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "pt": "Portuguese",
}


def detect_text_language(text: str) -> str:
    """Lightweight script heuristic for selecting TTS language when mode is 'auto'."""
    if not text:
        return "en-in"
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    if re.search(r"[\u3040-\u30FF]", text):
        return "ja"
    if re.search(r"[\uAC00-\uD7AF]", text):
        return "ko"
    if re.search(r"[\u4E00-\u9FFF]", text):
        return "zh"
    return "en-in"


def clean_text_for_speech(text: str) -> str:
    """Strip markdown, citation tags, and raw URLs while preserving Latin, CJK, and Devanagari punctuation."""
    cleaned = re.sub(
        r"\[(?:Doc|Web|Source)\s*\d+(?:\s*,\s*(?:(?:Doc|Web|Source)\s*)?\d+)*\]",
        "",
        text,
    )
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[`*_#>]+", "", cleaned)
    cleaned = re.sub(r"\s+([.,!?;:。！？；：、।])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def build_retrieval_query(
    question: str,
    history: Optional[List[Dict]] = None,
) -> str:
    """
    Expand short or pronoun-based follow-up questions with recent user topic
    context so FAISS and web search retrieve relevant results.
    """
    q = question.strip()
    if not history:
        return q

    is_short = len(q.split()) <= 8
    has_ref = bool(_FOLLOWUP_RE.search(q))
    if not (is_short or has_ref):
        return q

    last_user = ""
    for msg in reversed(history):
        if msg.get("role") == "user" and msg.get("content", "").strip():
            last_user = msg["content"].strip()
            break
    if not last_user or last_user.lower() == q.lower():
        return q

    topic = last_user[:140].strip()
    return f"{topic} — {q}"


def select_relevant_chunks(
    context_chunks: List[Tuple[Dict, float]],
    web_results: Optional[List[Dict]] = None,
) -> List[Tuple[Dict, float]]:
    """Filter low-relevance file chunks while keeping at least top match if no web results."""
    selected: List[Tuple[Dict, float]] = []
    for chunk, score in context_chunks:
        if score < 0.20 and (web_results or selected):
            continue
        selected.append((chunk, score))
    return selected


def build_sources(
    context_chunks: List[Tuple[Dict, float]],
    web_results: Optional[List[Dict]] = None,
) -> List[Dict]:
    """Build structured source citations matching [Doc N] and [Web N] labels."""
    sources: List[Dict] = []
    for idx, (chunk, score) in enumerate(context_chunks, 1):
        snippet = (chunk.get("text") or "").strip()
        if len(snippet) > 1400:
            snippet = snippet[:1400].rstrip() + "..."
        sources.append({
            "type": "file",
            "ref_label": f"Doc {idx}",
            "filename": chunk["filename"],
            "page_number": chunk["page_number"],
            "section": chunk.get("section"),
            "relevance_score": round(score, 3),
            "snippet": snippet,
        })

    web_idx = 0
    for item in web_results or []:
        if item.get("url"):
            web_idx += 1
            snippet = (item.get("snippet") or "").strip()
            sources.append({
                "type": "web",
                "ref_label": f"Web {web_idx}",
                "title": item.get("title") or item["url"],
                "url": item["url"],
                "snippet": snippet,
            })
    return sources


def _format_history(history: Optional[List[Dict]], max_turns: int = 8) -> str:
    """Format recent conversation turns concisely for prompt injection."""
    if not history:
        return ""
    lines = []
    for msg in history[-max_turns:]:
        role = (msg.get("role") or "user").lower()
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if len(content) > 900:
            content = content[:900].rstrip() + "..."
        speaker = "Assistant" if role == "assistant" else "User"
        lines.append(f"{speaker}: {content}")
    return "\n".join(lines)


def build_prompt(
    question: str,
    context_chunks: List[Tuple[Dict, float]],
    web_results: Optional[List[Dict]] = None,
    mode: str = "auto",
    history: Optional[List[Dict]] = None,
    language: str = "auto",
) -> str:
    """
    Build a prompt for Gemini combining conversation history, uploaded file chunks,
    web search results, and target response language.
    """
    sections = []

    history_text = _format_history(history)
    if history_text:
        sections.append("CONVERSATION HISTORY:\n" + history_text)

    if context_chunks:
        doc_parts = []
        for i, (chunk, _) in enumerate(context_chunks, 1):
            sec = f" — {chunk['section']}" if chunk.get("section") else ""
            source = f"{chunk['filename']} (Page/Section {chunk['page_number']}{sec})"
            doc_parts.append(f"[Doc {i}: {source}]\n{chunk['text']}")
        sections.append("UPLOADED FILE CONTEXT:\n" + "\n\n---\n\n".join(doc_parts))

    if web_results:
        web_parts = []
        web_idx = 0
        for item in web_results:
            if not item.get("url"):
                continue
            web_idx += 1
            web_parts.append(
                f"[Web {web_idx}: {item.get('title') or item['url']} ({item['url']})]\n{item.get('snippet', '')}"
            )
        if web_parts:
            sections.append("WEB SEARCH RESULTS:\n" + "\n\n---\n\n".join(web_parts))

    combined_context = "\n\n====================\n\n".join(sections)

    lang_norm = (language or "auto").strip().lower()
    lang_name = LANGUAGE_NAMES.get(lang_norm)
    if lang_name:
        lang_instruction = f"Respond in {lang_name} while keeping citation markers like [Doc N] or [Web N] unchanged."
    else:
        lang_instruction = (
            "Respond in the same language as the user's question (unless they ask for another language), "
            "keeping citation markers like [Doc N] or [Web N] unchanged."
        )

    if mode == "docs":
        instruction = (
            "You are a helpful document assistant. Answer the user's question based ONLY "
            "on the UPLOADED FILE CONTEXT (and follow-up context from CONVERSATION HISTORY when relevant). "
            "If the answer cannot be found in the files, "
            'say "I could not find the answer in the uploaded files." '
            f"Cite file sources inline using [Doc N]. {lang_instruction}"
        )
    else:
        instruction = (
            "You are an intelligent Open Query assistant. Answer the user's question clearly "
            "and accurately using the provided UPLOADED FILE CONTEXT and/or WEB SEARCH RESULTS "
            "when relevant, CONVERSATION HISTORY for follow-up continuity, or your general knowledge "
            "if no external context is needed. "
            f"When you use uploaded files, cite [Doc N]; when you use web results, cite [Web N]. {lang_instruction}"
        )

    if combined_context:
        return f"""{instruction}

{combined_context}

QUESTION: {question}

ANSWER:"""

    return f"""{instruction}

QUESTION: {question}

ANSWER:"""


def _is_transient_gemini_error(exc: Exception) -> bool:
    err_str = str(exc).lower()
    return any(
        k in err_str
        for k in ("429", "404", "503", "504", "quota", "unavailable", "high demand", "deadline", "timeout")
    )


def answer_question(
    question: str,
    context_chunks: List[Tuple[Dict, float]],
    api_key: str,
    web_results: Optional[List[Dict]] = None,
    mode: str = "auto",
    history: Optional[List[Dict]] = None,
    language: str = "auto",
) -> Dict:
    """
    Generate an answer using Gemini given optional file context, web results, history, and language.
    """
    genai.configure(api_key=api_key)
    used_chunks = select_relevant_chunks(context_chunks, web_results=web_results)
    prompt = build_prompt(
        question, used_chunks, web_results=web_results, mode=mode, history=history, language=language
    )
    no_retry = retry.Retry(predicate=lambda e: False)

    response = None
    last_error = None
    for model_name in GEMINI_MODELS:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(
                prompt,
                request_options={"retry": no_retry, "timeout": 25},
            )
            break
        except Exception as e:
            last_error = e
            if _is_transient_gemini_error(e):
                continue
            raise

    if response is None:
        raise last_error

    return {
        "answer": response.text,
        "sources": build_sources(used_chunks, web_results=web_results),
    }


def stream_answer_question(
    question: str,
    context_chunks: List[Tuple[Dict, float]],
    api_key: str,
    web_results: Optional[List[Dict]] = None,
    mode: str = "auto",
    history: Optional[List[Dict]] = None,
    language: str = "auto",
) -> Iterator[str]:
    """
    Stream Gemini answer text deltas for a question, retrieved context, history, and language.
    """
    genai.configure(api_key=api_key)
    prompt = build_prompt(
        question, context_chunks, web_results=web_results, mode=mode, history=history, language=language
    )
    no_retry = retry.Retry(predicate=lambda e: False)

    last_error = None
    for model_name in GEMINI_MODELS:
        emitted_any = False
        try:
            model = genai.GenerativeModel(model_name)
            response_stream = model.generate_content(
                prompt,
                stream=True,
                request_options={"retry": no_retry, "timeout": 35},
            )
            for chunk in response_stream:
                text = getattr(chunk, "text", None)
                if text:
                    emitted_any = True
                    yield text
            return
        except Exception as e:
            last_error = e
            if not emitted_any and _is_transient_gemini_error(e):
                continue
            raise

    if last_error is not None:
        raise last_error

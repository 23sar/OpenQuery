"""Question-answering engine using Gemini LLM with file context and web search."""

import re
import google.generativeai as genai
from google.api_core import retry
from typing import List, Dict, Tuple, Optional


def clean_text_for_speech(text: str) -> str:
    """Strip markdown, citation tags, and raw URLs so TTS sounds natural."""
    cleaned = re.sub(
        r"\[(?:Doc|Web|Source)\s*\d+(?:\s*,\s*(?:(?:Doc|Web|Source)\s*)?\d+)*\]",
        "",
        text,
    )
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[`*_#>]+", "", cleaned)
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def build_prompt(
    question: str,
    context_chunks: List[Tuple[Dict, float]],
    web_results: Optional[List[Dict]] = None,
    mode: str = "auto",
) -> str:
    """
    Build a prompt for Gemini combining uploaded file chunks and/or web search results.
    """
    sections = []

    if context_chunks:
        doc_parts = []
        for i, (chunk, _) in enumerate(context_chunks, 1):
            source = f"{chunk['filename']} (Page/Section {chunk['page_number']})"
            doc_parts.append(f"[Doc {i}: {source}]\n{chunk['text']}")
        sections.append("UPLOADED FILE CONTEXT:\n" + "\n\n---\n\n".join(doc_parts))

    if web_results:
        web_parts = []
        for i, item in enumerate(web_results, 1):
            web_parts.append(
                f"[Web {i}: {item['title']} ({item['url']})]\n{item['snippet']}"
            )
        sections.append("WEB SEARCH RESULTS:\n" + "\n\n---\n\n".join(web_parts))

    combined_context = "\n\n====================\n\n".join(sections)

    if mode == "docs":
        instruction = (
            "You are a helpful document assistant. Answer the user's question based ONLY "
            "on the UPLOADED FILE CONTEXT below. If the answer cannot be found in the files, "
            'say "I could not find the answer in the uploaded files." '
            "Cite file sources using [Doc N]."
        )
    else:
        instruction = (
            "You are an intelligent Open Query assistant. Answer the user's question clearly "
            "and accurately using the provided UPLOADED FILE CONTEXT and/or WEB SEARCH RESULTS "
            "when relevant, or your general knowledge if no external context is needed. "
            "When you use uploaded files, cite [Doc N]; when you use web results, cite [Web N]."
        )

    if combined_context:
        return f"""{instruction}

{combined_context}

QUESTION: {question}

ANSWER:"""

    return f"""{instruction}

QUESTION: {question}

ANSWER:"""


GEMINI_MODELS = ("gemini-3.6-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite")


def answer_question(
    question: str,
    context_chunks: List[Tuple[Dict, float]],
    api_key: str,
    web_results: Optional[List[Dict]] = None,
    mode: str = "auto",
) -> Dict:
    """
    Generate an answer using Gemini given optional file context and web results.

    Returns a dict with 'answer' and 'sources' keys.
    """
    genai.configure(api_key=api_key)
    prompt = build_prompt(question, context_chunks, web_results=web_results, mode=mode)
    no_retry = retry.Retry(predicate=lambda e: False)

    response = None
    last_error = None
    for model_name in GEMINI_MODELS:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(
                prompt,
                request_options={"retry": no_retry, "timeout": 20},
            )
            break
        except Exception as e:
            last_error = e
            err_str = str(e).lower()
            if any(
                k in err_str
                for k in ("429", "404", "503", "504", "quota", "unavailable", "high demand", "deadline", "timeout")
            ):
                continue
            raise

    if response is None:
        raise last_error
    answer_text = response.text

    sources = []
    seen_files = set()
    for chunk, score in context_chunks:
        if score < 0.20 and (web_results or seen_files):
            continue
        source_key = f"{chunk['filename']}|{chunk['page_number']}"
        if source_key not in seen_files:
            seen_files.add(source_key)
            sources.append({
                "type": "file",
                "filename": chunk["filename"],
                "page_number": chunk["page_number"],
                "relevance_score": round(score, 3),
            })

    for item in web_results or []:
        if item.get("url"):
            sources.append({
                "type": "web",
                "title": item.get("title") or item["url"],
                "url": item["url"],
            })

    return {
        "answer": answer_text,
        "sources": sources,
    }

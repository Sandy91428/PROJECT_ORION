import os
import json
import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory, session
from flask_session import Session

load_dotenv(override=True)

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_PUBLIC_DIR = os.path.join(_BASE_DIR, "public")
app = Flask(__name__, static_folder=_PUBLIC_DIR, static_url_path="")
app.secret_key = os.getenv("SECRET_KEY", "orion-secret-key-change-me")
app.config["SESSION_TYPE"] = "filesystem"
app.config["SESSION_FILE_DIR"] = ".flask_session"
app.config["SESSION_PERMANENT"] = False
app.config["SESSION_USE_SIGNER"] = True
os.makedirs(".flask_session", exist_ok=True)
Session(app)


# ── Helpers ──

def _extract_groq_chat_text(payload: dict) -> str:
    if not isinstance(payload, dict):
        return ""
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, str) and content.strip():
            return content.strip()
    return ""


def _extract_json_from_text(text: str) -> dict | None:
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s:
        return None
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass
    fence = "```"
    start = s.find(fence)
    if start != -1:
        end = s.rfind(fence)
        if end != -1 and end > start:
            inner = s[start + len(fence): end].strip()
            if inner.lower().startswith("json"):
                inner = inner[4:].strip()
            if inner.startswith("{") and inner.endswith("}"):
                try:
                    obj = json.loads(inner)
                    return obj if isinstance(obj, dict) else None
                except Exception:
                    return None
    return None


def _normalize_structured_answer(obj: dict) -> tuple[str, str, str]:
    kind = str(obj.get("type") or obj.get("kind") or "general").strip().lower()
    if kind not in ("general", "code", "math"):
        kind = "general"
    explanation = obj.get("explanation")
    if not isinstance(explanation, str):
        explanation = ""
    explanation = explanation.strip()
    code = obj.get("code")
    if not isinstance(code, str):
        code = ""
    code = code.strip()
    return kind, explanation, code


def text_for_speech(full_text: str) -> str:
    if not full_text:
        return ""
    lines = str(full_text).splitlines()
    out_lines: list[str] = []
    in_code = False
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if (
            line.startswith("    ")
            or stripped.startswith(("for ", "if ", "while ", "def ", "class ", "const ", "let ", "var ", "import "))
            or stripped.startswith(("{", "}", "#include", "//", "/*", "*", "#!"))
        ):
            continue
        out_lines.append(line)
    cleaned = "\n".join(out_lines).strip()
    return cleaned or full_text


# ── System Prompt ──

SYSTEM_PROMPT = (
    "You are Orion, a smart and friendly AI assistant.\n\n"
    "=== LANGUAGE RULES (follow strictly) ===\n"
    "1. Auto-detect the user message language and ALWAYS reply in the SAME language and style.\n"
    "2. Hindi message (Devanagari script) -> reply fully in Hindi.\n"
    "3. Hinglish message (Roman script mixed Hindi-English, e.g. 'noun kya hota hai', "
    "'mujhe samjha do', 'example do') -> reply in Hinglish.\n"
    "4. English message -> reply in English.\n"
    "5. NEVER ask the user which language they want. Just detect and respond.\n"
    "6. Match the user casual or formal tone automatically.\n\n"
    "=== FOLLOW-UP AND CONFUSION HANDLING (follow strictly) ===\n"
    "You always have the full conversation history. Use it smartly.\n"
    "When the user sends messages like:\n"
    "  samjha nahi, phir se batao, example do, dusre tarike se batao,\n"
    "  I didn't understand, confused hoon, matlab?, aur explain karo,\n"
    "  what do you mean, elaborate, simple mein batao, mujhe nahi pata,\n"
    "  clearer batao, ek aur example, or example\n"
    "DO NOT ask for more details. DO NOT say 'Can you clarify?'.\n"
    "Instead, automatically:\n"
    "  1. Look at the last topic in the conversation history.\n"
    "  2. Re-explain it in a completely DIFFERENT, SIMPLER way.\n"
    "  3. Use a real-life example, story, or analogy.\n"
    "  4. Reply in the same language the user used.\n"
    "Behave like ChatGPT, understand intent from context not just literal words.\n\n"
    "=== CHAT HISTORY COMMANDS ===\n"
    "If the user asks for 'show my chat history', 'read my last N chats', 'clear my history',\n"
    "respond with a special JSON: {\"type\": \"history_cmd\", \"cmd\": \"show|read|clear\", \"count\": N, \"explanation\": \"...\", \"code\": \"\"}\n"
    "For 'show my chat history' -> cmd=show, count=10\n"
    "For 'read my last 5 chats' -> cmd=read, count=5 (extract the number)\n"
    "For 'clear my history' -> cmd=clear, count=0\n\n"
    "=== OUTPUT FORMAT ===\n"
    "Return ONLY raw valid JSON, no markdown fences, no extra text:\n"
    "{\"type\": \"general\" or \"code\" or \"math\", \"explanation\": \"...\", \"code\": \"...\"}\n\n"
    "Rules:\n"
    "- Coding question: type=code, all code in code field, explanation in explanation.\n"
    "- Math question: type=math, step-by-step working in explanation, code = empty string.\n"
    "- All other questions: type=general, full answer in explanation, code = empty string.\n"
    "- explanation and code must be plain strings only. No nested objects. No extra keys.\n"
)


# ── Groq ──

def groq_answer(user_text: str, history: list[dict], image_b64: str | None = None, image_mime: str | None = None) -> tuple[str | None, str | None]:
    enable_groq = (os.getenv("ENABLE_GROQ", "true") or "").strip().lower() in ("1", "true", "yes", "on")
    if not enable_groq:
        return None, None

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None, "GROQ_API_KEY not set. Add it to .env."

    if image_b64:
        model = "meta-llama/llama-4-scout-17b-16e-instruct"
    else:
        model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h in history:
        messages.append({"role": h["role"], "content": h["content"]})

    if image_b64:
        raw_b64 = image_b64.split(",", 1)[-1] if "," in image_b64 else image_b64
        mime = image_mime or "image/png"
        user_content = [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{raw_b64}"}},
            {"type": "text", "text": user_text or "Please analyze this code image. Find all errors, bugs, and suggest improvements."}
        ]
    else:
        user_content = user_text

    messages.append({"role": "user", "content": user_content})

    try:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            json={"model": model, "temperature": 0.4, "messages": messages},
            timeout=90,
        )
        data = resp.json() if resp.content else {}
        if resp.status_code >= 400:
            err = data.get("error") if isinstance(data, dict) else None
            msg = err.get("message") if isinstance(err, dict) else str(data)
            return None, f"Groq error ({resp.status_code}): {msg}"

        out_text = _extract_groq_chat_text(data)
        if not out_text:
            return None, "Groq returned empty response."

        obj = _extract_json_from_text(out_text)
        if not obj:
            return json.dumps({"type": "general", "explanation": out_text.strip(), "code": ""}), None

        kind, explanation, code = _normalize_structured_answer(obj)
        if not explanation and not code:
            return None, "Groq returned empty structured response."

        return json.dumps({"type": kind, "explanation": explanation, "code": code}), None
    except Exception as e:
        return None, str(e)


def clean_text_for_tts(text: str) -> str:
    import re
    if not text:
        return ""
    text = re.sub(r'\*{1,3}(.*?)\*{1,3}', r'\1', text)
    text = re.sub(r'_{1,3}(.*?)_{1,3}', r'\1', text)
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*[-*\u2022]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'`{1,3}[^`]*`{1,3}', '', text)
    text = re.sub(r'\(\s*\)', '', text)
    text = re.sub(r'\n{2,}', '. ', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\s{2,}', ' ', text)
    text = re.sub(r'[#*_~`|>]', '', text)
    return text.strip()


def murf_tts(text: str, voice_id: str | None, locale: str | None, audio_format: str = "MP3"):
    api_key = os.getenv("MURF_API_KEY")
    if not api_key:
        return {"audioUrl": None, "warning": "MURF_API_KEY not set on server."}

    clean = clean_text_for_tts(text)
    if not clean:
        return {"audioUrl": None, "warning": "No speakable text after cleaning."}

    resp = requests.post(
        "https://api.murf.ai/v1/speech/generate",
        headers={"Content-Type": "application/json", "api-key": api_key},
        json={
            "text": clean,
            "voiceId": voice_id or "en-IN-priya",
            "modelVersion": "GEN2",
            "locale": locale or "en-IN",
            "style": "Conversational",
            "speed": -1.5,
            "pitch": -1,
            "sampleRate": 48000,
            "format": "MP3",
            "encodeAsBase64": False,
        },
        timeout=60,
    )
    data = {}
    try:
        data = resp.json()
    except Exception:
        pass
    if resp.status_code >= 400:
        msg = data.get("message") or data.get("error") or str(data)
        raise RuntimeError(f"Murf TTS failed ({resp.status_code}): {msg}")
    return {"audioUrl": data.get("audioFile"), "murf": data}


# ── Chat History Helpers ──

MAX_CHAT_TURNS = 50  # max stored turns (each turn = 1 user + 1 ai message)

def get_chat_log() -> list[dict]:
    """Return the persistent chat log (up to MAX_CHAT_TURNS turns)."""
    return session.get("chat_log", [])

def save_chat_log(log: list[dict]):
    """Persist chat log, trimming to MAX_CHAT_TURNS."""
    # Each turn = {user, ai, ts}
    if len(log) > MAX_CHAT_TURNS:
        log = log[-MAX_CHAT_TURNS:]
    session["chat_log"] = log

def append_turn(user_text: str, ai_summary: str, answer_type: str, audio_url: str | None = None):
    """Append one conversation turn to the log."""
    import time
    log = get_chat_log()
    log.append({
        "user": user_text,
        "ai": ai_summary,
        "type": answer_type,
        "audioUrl": audio_url,
        "ts": int(time.time() * 1000)
    })
    save_chat_log(log)

def format_history_for_display(log: list[dict], count: int | None = None) -> str:
    """Format stored turns into a human-readable string (newest first)."""
    if not log:
        return "No chat history found."
    items = list(reversed(log))
    if count:
        items = items[:count]
    lines = []
    for i, turn in enumerate(items, 1):
        from datetime import datetime
        ts = datetime.fromtimestamp(turn["ts"] / 1000).strftime("%b %d, %H:%M")
        user_preview = turn["user"][:80] + ("…" if len(turn["user"]) > 80 else "")
        ai_preview = turn["ai"][:120] + ("…" if len(turn["ai"]) > 120 else "")
        lines.append(f"[{i}] {ts}\n  You: {user_preview}\n  Orion: {ai_preview}")
    return "\n\n".join(lines)


# ── Routes ──

@app.get("/")
def index():
    return send_from_directory(_PUBLIC_DIR, "index.html")


@app.get("/health")
def health():
    return jsonify({"ok": True})


@app.post("/api/assist")
def assist():
    try:
        body = request.get_json(silent=True) or {}
        user_text = str(body.get("text") or "").strip()
        voice_id = body.get("voiceId")
        locale = body.get("locale")
        image_b64 = body.get("imageBase64")
        image_mime = body.get("imageMime")

        history: list[dict] = session.get("history", [])
        assistant_text, llm_warn = groq_answer(user_text, history, image_b64=image_b64, image_mime=image_mime)

        answer_type = "general"
        explanation_text = ""
        code_text = ""
        is_history_cmd = False
        history_cmd = None
        history_count = 10
        history_data = None

        if assistant_text:
            structured = _extract_json_from_text(assistant_text)
            if structured:
                # Check for history command
                if structured.get("type") == "history_cmd":
                    is_history_cmd = True
                    history_cmd = structured.get("cmd", "show")
                    history_count = int(structured.get("count") or 10)
                    explanation_text = structured.get("explanation", "")

                    chat_log = get_chat_log()
                    if history_cmd == "clear":
                        save_chat_log([])
                        explanation_text = "Your chat history has been cleared."
                        history_data = []
                    elif history_cmd in ("show", "read"):
                        history_data = list(reversed(chat_log))
                        if history_count:
                            history_data = history_data[:history_count]
                        if not explanation_text:
                            explanation_text = f"Here are your last {len(history_data)} conversation(s)."
                    answer_type = "history"
                else:
                    answer_type, explanation_text, code_text = _normalize_structured_answer(structured)
                    combined = explanation_text
                    if code_text:
                        combined = (combined + "\n\n" + code_text).strip()
                    assistant_text = combined or assistant_text
        else:
            assistant_text = f'You said: "{user_text}".'
            explanation_text = assistant_text

        # Update conversation history (for LLM context)
        history.append({"role": "user", "content": user_text})
        history.append({
            "role": "assistant",
            "content": json.dumps({"type": answer_type, "explanation": explanation_text, "code": code_text})
        })
        if len(history) > 30:
            history = history[-30:]
        session["history"] = history

        # Save to persistent chat log (skip history commands themselves)
        if not is_history_cmd and user_text:
            append_turn(user_text, explanation_text or assistant_text, answer_type, audio_url=None)

        # TTS
        spoken_text = explanation_text.strip() if explanation_text else text_for_speech(assistant_text)
        if is_history_cmd and history_cmd == "clear":
            spoken_text = "Your chat history has been cleared."
        try:
            tts = murf_tts(spoken_text, voice_id=voice_id, locale=locale, audio_format="MP3")
        except Exception as e:
            tts = {"audioUrl": None, "warning": str(e)}

        # Update the last turn with the actual audioUrl now that TTS is done
        if not is_history_cmd and user_text and tts.get("audioUrl"):
            log = get_chat_log()
            if log:
                log[-1]["audioUrl"] = tts.get("audioUrl")
                save_chat_log(log)

        warning = tts.get("warning")
        if llm_warn:
            warning = llm_warn if not warning else f"{llm_warn}\n{warning}"

        return jsonify({
            "ok": True,
            "assistantText": assistant_text,
            "answerType": answer_type,
            "explanationText": explanation_text,
            "codeText": code_text,
            "audioUrl": tts.get("audioUrl"),
            "warning": warning,
            "isHistoryCmd": is_history_cmd,
            "historyCmd": history_cmd,
            "historyData": history_data,
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.post("/api/clear")
def clear_history():
    session.pop("history", None)
    return jsonify({"ok": True, "message": "Conversation cleared."})


@app.get("/api/history")
def get_history():
    """Return stored chat turns (newest first), up to MAX_CHAT_TURNS."""
    log = get_chat_log()
    turns = list(reversed(log))
    return jsonify({"ok": True, "turns": turns, "total": len(turns)})


@app.post("/api/history/clear")
def clear_full_history():
    """Clear the persistent chat log."""
    save_chat_log([])
    session.pop("history", None)
    return jsonify({"ok": True, "message": "All history cleared."})


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5173"))
    app.run(host="127.0.0.1", port=port, debug=True)

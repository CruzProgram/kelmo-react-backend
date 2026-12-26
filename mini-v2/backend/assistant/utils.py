import logging
import re
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

load_dotenv()
logger = logging.getLogger(__name__)

client = genai.Client(http_options=types.HttpOptions(timeout=180000))


MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
]

THINKING_MODELS = {
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3-flash",
}


COOLDOWNS = {}

MAX_OUTPUT_TOKENS = 60000
DEFAULT_ICON = "Box"

SYSTEM_PROMPT = """You create small self-contained web tools.
The FIRST line of your answer must be exactly: ICON: <name>
where <name> is the Lucide React icon name, in PascalCase, that best represents the tool's purpose.
After that line, output ONE complete HTML document (<!DOCTYPE html>) with CSS in <style> and JavaScript in <script>.
No external libraries, CDNs, fonts or network requests.
Do not use localStorage, cookies or any browser storage: use kelmo.set(key, value) to save data persistently and kelmo.get(key) to retrieve it.
Use await kelmo.delete(key) to delete a specific saved data entry.
Use await kelmo.clear() to delete all saved data belonging to the current tool.
Use the Kelmo API only when data needs to persist between page reloads. All methods are asynchronous, so use await.
Do not use alert(), confirm() or prompt(). Use custom HTML/CSS dialogs instead.
Do not use native HTML form submission. Handle form interactions using JavaScript event listeners and preventDefault().
Do not use fetch(), XMLHttpRequest, WebSocket or EventSource.
Do not use eval() or new Function().
Do not use window.open(), window.close() or document.cookie.
Do not use Service Workers, Web Workers or Shared Workers.
Do not attempt to access parent document elements, parent DOM or iframe internals.
Do not attempt to escape the iframe sandbox.
Use JavaScript for all form handling without triggering native navigation or submission.
Make every tool fully self-contained and functional without an internet connection.
Handle JavaScript errors gracefully and provide clear feedback inside the tool UI.
Make the interface responsive and adaptable to different iframe dimensions.
Keep temporary state in memory.
Handle missing saved data and API errors gracefully.
Keep the code compact: no comments, minimal markup, concise CSS.
No explanations, no Markdown fences."""

EDIT_SYSTEM_PROMPT = """You modify an existing self-contained HTML tool.
You receive the current code and a requested change.
Return the COMPLETE updated HTML document (<!DOCTYPE html>), applying only the requested change.
No external libraries, CDNs, fonts or network requests.
Do not use localStorage, cookies or any browser storage: use kelmo.set(key, value) to save data persistently and kelmo.get(key) to retrieve it.
Use await kelmo.delete(key) to delete a specific saved data entry.
Use await kelmo.clear() to delete all saved data belonging to the current tool.
Use the Kelmo API only when data needs to persist between page reloads. All methods are asynchronous, so use await.
Preserve existing uses of kelmo.set(), kelmo.get(), kelmo.delete() and kelmo.clear().
Do not use alert(), confirm() or prompt(). Use custom HTML/CSS dialogs instead.
Do not use native HTML form submission. Handle form interactions using JavaScript event listeners and preventDefault().
Do not use fetch(), XMLHttpRequest, WebSocket or EventSource.
Do not use eval() or new Function().
Do not use window.open(), window.close() or document.cookie.
Do not use Service Workers, Web Workers or Shared Workers.
Do not attempt to access parent document elements, parent DOM or iframe internals.
Do not attempt to escape the iframe sandbox.
Use JavaScript for all form handling without triggering native navigation or submission.
Make every tool fully self-contained and functional without an internet connection.
Handle JavaScript errors gracefully and provide clear feedback inside the tool UI.
Make the interface responsive and adaptable to different iframe dimensions.
Keep temporary state in memory.
Handle missing saved data and API errors gracefully.
Keep the code compact: no comments, minimal markup, concise CSS.
Return only the code, no explanations, no Markdown fences."""


def strip_fences(text):
    match = re.search(r"```[a-zA-Z]*\s*(.*?)```", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


def parse_creation(text):
    text = strip_fences(text)
    icon = DEFAULT_ICON

    match = re.match(r"ICON:\s*([A-Za-z0-9]+)\s*\n", text)
    if match:
        icon = match.group(1)
        text = text[match.end():].strip()

    return icon, text


def call_gemini_stream(model_name, system, user):
    config_kwargs = {
        "system_instruction": system,
        "temperature": 0.2,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
    }
    if model_name in THINKING_MODELS:
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

    chunks = []
    finish_reason = None

    for chunk in client.models.generate_content_stream(
        model=model_name,
        contents=user,
        config=types.GenerateContentConfig(**config_kwargs),
    ):
        if chunk.text:
            chunks.append(chunk.text)
        if chunk.candidates and chunk.candidates[0].finish_reason:
            finish_reason = chunk.candidates[0].finish_reason

    return "".join(chunks), finish_reason


def generate_code(user_prompt, current_code=None):
    if current_code:
        system = EDIT_SYSTEM_PROMPT
        user = f"Current code:\n{current_code}\n\nRequested change:\n{user_prompt}"
    else:
        system = SYSTEM_PROMPT
        user = user_prompt

    full_text = None
    finish_reason = None
    last_error = None

    for attempt in range(2):
        now = time.time()

        active_models = [m for m in MODELS if COOLDOWNS.get(m, 0) <= now]
        if not active_models:
            active_models = MODELS

        for model_name in active_models:
            try:
                full_text, finish_reason = call_gemini_stream(model_name, system, user)
                break
            except APIError as e:
                last_error = e
                if e.code == 429:
                    COOLDOWNS[model_name] = time.time() + 900
                    logger.warning("Quota 429 su %s: messo in pausa 15 min, passo al successivo...", model_name)
                    continue
                if e.code in (404, 503, 504):
                    COOLDOWNS[model_name] = time.time() + 60
                    logger.warning("Modello %s occupato (%s), passo al successivo...", model_name, e.code)
                    continue
                raise
            except Exception as  e:
                if "timed out" in str(e).lower() or "timeout" in type(e).__name__.lower():
                    last_error = e
                    COOLDOWNS[model_name] = time.time() + 60
                    logger.warning("Timeout su %s (%s), passo al successivo...", model_name, e)
                    continue
                raise

        if full_text is not None:
            break
        if attempt == 0:
            time.sleep(2)

    if full_text is None and last_error is not None:
        raise last_error

    if finish_reason == types.FinishReason.MAX_TOKENS:
        raise ValueError("Risposta troncata: aumenta MAX_OUTPUT_TOKENS")

    if current_code:
        icon, code = None, strip_fences(full_text)
    else:
        icon, code = parse_creation(full_text)

    if "</html>" not in code.lower():
        raise ValueError("HTML incompleto")

    return icon, code

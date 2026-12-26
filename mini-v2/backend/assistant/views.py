import json
import logging
import re

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST
from google.genai.errors import APIError

from .utils import generate_code

logger = logging.getLogger(__name__)

MAX_PROMPT_LENGTH = 2000
MAX_CODE_LENGTH = 40000


def safe_json_load(request):
    try:
        return json.loads(request.body)
    except json.JSONDecodeError:
        return None


def extract_retry_after(error_message):
    match = re.search(r"retry in (\d+(?:\.\d+)?s)", error_message, re.IGNORECASE)
    return match.group(1) if match else "60s"


@csrf_exempt
@require_POST
def generate_code_view(request):
    data = safe_json_load(request)

    if not isinstance(data, dict):
        return JsonResponse({"error": "invalidJSON"}, status=400)

    prompt = data.get("prompt")
    current_code = data.get("code")

    if not isinstance(prompt, str) or not prompt.strip():
        return JsonResponse({"error": "invalidPrompt"}, status=400)

    if len(prompt) > MAX_PROMPT_LENGTH:
        return JsonResponse({"error": "promptTooLong"}, status=400)

    if current_code is not None:
        if not isinstance(current_code, str):
            return JsonResponse({"error": "invalidCode"}, status=400)
        if len(current_code) > MAX_CODE_LENGTH:
            return JsonResponse({"error": "codeTooLong"}, status=400)

    try:
        icon, code = generate_code(prompt.strip(), current_code)

    except APIError as e:
        logger.warning("Gemini API error (%s): %s", e.code, e.message)

        if e.code == 429:
            retry_after = extract_retry_after(str(e.message))
            return JsonResponse({"error": "rateLimited", "retryAfter": retry_after}, status=429)

        if e.code == 400 and "token" in str(e.message).lower():
            return JsonResponse({"error": "requestTooLarge"}, status=400)

        return JsonResponse({"error": "generationFailed"}, status=502)

    except Exception:
        logger.exception("Errore nella generazione del codice")
        return JsonResponse({"error": "generationFailed"}, status=502)

    return JsonResponse({"condition": "success", "icon": icon, "code": code})

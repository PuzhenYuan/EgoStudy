"""Visual annotation from ordered video frames using a multimodal language model."""

import base64
import fcntl
import hashlib
import io
import json
import os
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

import httpx
import numpy as np
from PIL import Image

CAMERA_PROMPT = (
    "Describe motion of the main camera relative to stationary background features. "
    "Distinguish head rotation or translation from a moving hand or object. "
    "Set camera to an English sentence beginning 'This is an ego-view video' describing "
    "the dominant turn, translation or static view. Use 'unclear' if it cannot be determined."
)


def caption(item, subject):
    action = " ".join(item["action"].split())
    camera = " ".join(item["camera"].split())
    if not action.startswith(subject) or not camera.lower().startswith("this is an ego-view video"):
        raise ValueError("Expected one action sentence and one camera sentence")
    if min(len(action.split()), len(camera.split())) < 6:
        raise ValueError("Incomplete visual caption")
    return f"{action.rstrip('.')}. {camera.rstrip('.')}."


class Annotator:
    def __init__(self, cache, request_slots=None):
        base_url = os.getenv("CAPTION_BASE_URL", "").strip()
        api_key = os.getenv("CAPTION_API_KEY", "").strip()
        if not base_url or not api_key:
            raise ValueError("Set CAPTION_BASE_URL and CAPTION_API_KEY for the caption API")

        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.fragment:
            raise ValueError("CAPTION_BASE_URL must be an absolute HTTP(S) URL without a fragment")
        params = parse_qsl(url.query, keep_blank_values=True)
        # Move the model selector into the request body and keep other query parameters in the URL.
        self.model = dict(params).get("model") or None
        query = urlencode([(key, value) for key, value in params if key != "model"])
        path = url.path.rstrip("/").removesuffix("/chat/completions")
        url = url._replace(path=path, query=query)
        self.endpoint = url.geturl()
        self.chat_url = url._replace(path=path + "/chat/completions").geturl()
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.request_slots = request_slots if request_slots is not None else nullcontext()
        self.client = httpx.Client(headers={"Authorization": f"Bearer {api_key}"}, timeout=180)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.client.close()

    def _remote_answer(self, content):
        """Send the frame representation used for cache keys as a multimodal chat message."""
        parts = [
            {"type": "text", "text": part["text"]}
            if part["type"] == "input_text"
            else {"type": "image_url", "image_url": {"url": part["image_url"]}}
            for part in content
        ]
        payload = {"messages": [{"role": "user", "content": parts}]}
        if self.model is not None:
            payload["model"] = self.model
        with self.request_slots:
            response = self.client.post(self.chat_url, json=payload)
        response.raise_for_status()
        choices = response.json().get("choices")
        if not choices:
            raise ValueError("Empty caption response")
        answer = choices[0]["message"]["content"]
        if isinstance(answer, list):
            answer = "".join(part["text"] for part in answer if part.get("type") == "text")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Expected text in the caption response")
        return answer

    def infer(self, prompt, frames, fps, validate, *, include_frame_times=True):
        """Cache only validated results. Model, endpoint, prompt and images identify a request."""
        content = [{"type": "input_text", "text": prompt + " Return only a JSON object."}]
        # Four observations per second; cap long clips while retaining both endpoints.
        count = max(2, min(96, round(4 * len(frames) / fps)))
        indices = np.unique(np.linspace(0, len(frames) - 1, count).round().astype(int))
        for i in indices:
            buf = io.BytesIO()
            Image.fromarray(frames[i]).save(buf, format="JPEG", quality=80)
            image = base64.b64encode(buf.getvalue()).decode("ascii")
            if include_frame_times:
                content.append({"type": "input_text", "text": f"Frame {i} at {i / fps:.3f} s"})
            content.append({"type": "input_image", "image_url": "data:image/jpeg;base64," + image})
        digest = hashlib.sha256(json.dumps([self.endpoint, self.model, content]).encode()).hexdigest()
        target = self.cache / (digest + ".json")
        if target.exists():
            return validate(json.loads(target.read_text()))
        # The same clip can occur in two recordings. Share its first validated
        # response across processes, using a bounded number of lock files.
        locks = self.cache / ".locks"
        locks.mkdir(exist_ok=True)
        with (locks / digest[:3]).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists():
                return validate(json.loads(target.read_text()))
            return self._infer_uncached(content, validate, target)

    def _infer_uncached(self, content, validate, target):
        for attempt in range(4):
            try:
                raw = self._remote_answer(content)
                raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                answer = json.loads(raw)
                result = validate(answer)
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                if status not in (408, 409, 429) and status < 500:
                    message = f"Caption service rejected the request (HTTP {status})."
                    if self.model is None and status in (400, 422):
                        message += " Add ?model=YOUR_MODEL_ID to CAPTION_BASE_URL if your API requires it."
                    raise RuntimeError(message) from None
                reason = f"HTTP {status}"
            except (httpx.RequestError, ValueError, TypeError, KeyError, AttributeError) as error:
                reason = type(error).__name__
            else:
                with tempfile.NamedTemporaryFile("w", dir=self.cache, delete=False) as f:
                    json.dump(answer, f)
                os.replace(f.name, target)
                return result
            if attempt < 3:
                time.sleep(2**attempt)
        raise RuntimeError(
            f"Caption service returned no usable annotation after four attempts ({reason})"
        )

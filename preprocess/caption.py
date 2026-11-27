"""Visual annotation from ordered, timestamped frames using a multimodal language model."""

import base64
import hashlib
import io
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from openai import APIConnectionError, APIStatusError, OpenAI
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
    def __init__(self, cache):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.local_model = None
        local = os.getenv("CAPTION_LOCAL_MODEL")
        if local:
            from .local_caption import LocalCaptionModel

            self.local_model = LocalCaptionModel(local)
            self.model = local
            self.endpoint = "local"
            return
        self.provider = os.getenv("CAPTION_PROVIDER", "ark").lower()
        if self.provider == "easyrouter":
            endpoint = "https://easyrouter.io/v1"
            model = "gemini-3-flash-preview"
            key = os.getenv("CAPTION_API_KEY")
        elif self.provider == "ark":
            endpoint = "https://ark.cn-beijing.volces.com/api/v3"
            model = "doubao-seed-2-1-pro-260628"
            key = os.getenv("CAPTION_API_KEY") or os.getenv("ARK_API_KEY")
        else:
            raise ValueError("CAPTION_PROVIDER must be easyrouter or ark")
        self.endpoint = os.getenv("CAPTION_BASE_URL", endpoint)
        self.model = os.getenv("CAPTION_MODEL", model)
        if not key:
            raise ValueError("Export CAPTION_API_KEY for the video annotation service")
        self.client = OpenAI(base_url=self.endpoint, api_key=key, max_retries=0, timeout=180)

    def _remote_answer(self, content):
        if self.provider == "easyrouter":
            parts = [
                {"type": "text", "text": part["text"]}
                if part["type"] == "input_text"
                else {"type": "image_url", "image_url": {"url": part["image_url"]}}
                for part in content
            ]
            response = self.client.chat.completions.create(
                model=self.model, messages=[{"role": "user", "content": parts}]
            )
            if not response.choices or not response.choices[0].message.content:
                raise ValueError("Empty caption response")
            return response.choices[0].message.content
        response = self.client.responses.create(
            model=self.model, input=[{"role": "user", "content": content}]
        )
        return response.output_text

    def infer(self, prompt, frames, fps, validate):
        """Cache only validated results. Model, endpoint, prompt and images identify a request."""
        content = [{"type": "input_text", "text": prompt + " Return only a JSON object."}]
        # Four observations per second; cap long clips while retaining both endpoints.
        count = max(2, min(96, round(4 * len(frames) / fps)))
        indices = np.unique(np.linspace(0, len(frames) - 1, count).round().astype(int))
        for i in indices:
            buf = io.BytesIO()
            Image.fromarray(frames[i]).save(buf, format="JPEG", quality=80)
            image = base64.b64encode(buf.getvalue()).decode("ascii")
            content.extend(
                [
                    {"type": "input_text", "text": f"Frame {i} at {i / fps:.3f} s"},
                    {"type": "input_image", "image_url": "data:image/jpeg;base64," + image},
                ]
            )
        digest = hashlib.sha256(json.dumps([self.endpoint, self.model, content]).encode()).hexdigest()
        target = self.cache / (digest + ".json")
        if target.exists():
            return validate(json.loads(target.read_text()))
        for attempt in range(4):
            try:
                if self.local_model is None:
                    raw = self._remote_answer(content)
                else:
                    # Validation feedback gives a deterministic local decoder a different retry prompt.
                    hint = (
                        ""
                        if attempt == 0
                        else " Recheck the JSON schema, frame bounds and sentence openings."
                    )
                    raw = self.local_model.answer(prompt + hint, frames, indices, fps)
                raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                answer = json.loads(raw)
                result = validate(answer)
            except APIStatusError as error:
                if error.status_code not in (408, 409, 429) and error.status_code < 500:
                    raise RuntimeError(
                        f"Caption service rejected the request (HTTP {error.status_code})"
                    ) from None
                reason = f"HTTP {error.status_code}"
            except (APIConnectionError, ValueError, TypeError, KeyError, AttributeError) as error:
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

import json
import os
from urllib.parse import urlsplit

from .common import TEMPERATURE, seed_for


def endpoint(model, url=None):
    import httpx
    from openai import OpenAI

    if url is None:
        url = "https://api.openai.com/v1"
        key = os.environ.get("OPENAI_API_KEY")
        if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
            raise ValueError("Set OPENAI_API_KEY in the environment")
    else:
        address = urlsplit(url)
        if address.username or address.password or address.query or address.fragment:
            raise ValueError("Use a plain endpoint URL and environment credentials")
        key = os.environ.get("VLLM_API_KEY") or "local"
    client = OpenAI(
        api_key=key,
        base_url=url,
        max_retries=3,
        timeout=600,
        http_client=httpx.Client(
            follow_redirects=False,
            timeout=600,
            trust_env=urlsplit(url).hostname not in ("localhost", "127.0.0.1", "::1"),
        ),
    )

    def generate(messages, **params):
        if params.setdefault("temperature", TEMPERATURE) < TEMPERATURE:
            raise ValueError(f"Temperature must be at least {TEMPERATURE}")
        return client.chat.completions.create(model=model, messages=messages, **params)

    return generate


class Generator:
    def __init__(
        self, model, temperature, limit, tokenizer=None, seed=None, qid=None, role="research"
    ):
        self.model, self.temperature, self.limit = model, temperature, limit
        self.tokenizer, self.seed, self.qid, self.role = tokenizer, seed, qid, role
        self.calls, self.clips, self.errors = [], [], []
        self.count = 0

    def generate_single(self, prompt, schema=None):
        try:
            return self.generate(prompt, schema)
        except Exception as exc:
            self.errors.append(type(exc).__name__)
            raise

    def generate(self, text, schema):
        self.count += 1
        if self.tokenizer and len(text) > 22000:
            tok = self.tokenizer
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) > 30100:
                self.clips.append(self.count)
                text = (
                    tok.decode(ids[:27600])
                    + "\n[... omitted for context limit ...]\n"
                    + tok.decode(ids[-2300:])
                )
        params = {"temperature": self.temperature, "max_tokens": self.limit, "top_p": 1.0}
        is_situation = isinstance(schema, dict) and "situation" in schema.get("properties", {})
        if self.seed is not None:
            params["seed"] = seed_for(self.seed, f"{self.qid}/{self.role}/{self.count}")
        if is_situation:
            params["extra_body"] = {"structured_outputs": {"json": schema}}
        for attempt in range(3):
            if attempt:
                params["extra_body"] = {
                    "structured_outputs": {"regex": r'\{"situation": "[^"\\\x00-\x1f]+"\}'}
                }
                params["seed"] = (
                    seed_for(self.seed, f"{self.qid}/{self.role}/{self.count}") + attempt - 1
                )
            out = self.model([{"role": "user", "content": text}], **params)
            response = out.model_dump()
            usage = response.get("usage") or {}
            choice = out.choices[0]
            content = (choice.message.content or "").split("</think>")[-1]
            obj = None
            if schema:
                try:
                    obj = json.loads(content[content.index("{") : content.rindex("}") + 1])
                except ValueError:
                    pass
            self.calls.append(
                {
                    "role": self.role,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "total_tokens": usage.get("total_tokens"),
                    "finish_reason": choice.finish_reason,
                    "warning": bool(schema and not obj) or choice.finish_reason == "length",
                }
            )
            if not is_situation or (
                isinstance(obj, dict)
                and isinstance(obj.get("situation"), str)
                and obj["situation"].strip()
            ):
                return {"text": content, "json": obj, "response": response}
        raise RuntimeError("Invalid situation")

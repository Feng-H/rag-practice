"""LLM 抽象层：任意 OpenAI 兼容端点 + 无 Key 时的降级路径。

学习要点：RAG 的「G」只是一次普通 chat 调用。把 LLM 抽象成一个只有
`chat()` 的接口，后面所有阶段（GraphRAG 的抽取、Agent 的规划）都能复用，
也能在无 Key 时用规则实现顶替，从而看清「检索」与「生成」各自贡献了什么。
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from .config import SETTINGS, Settings


class LLMUnavailable(RuntimeError):
    pass


class BaseLLM:
    name = "base"
    available = False

    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int | None = None) -> str:
        raise LLMUnavailable("未配置 LLM")

    def complete(self, prompt: str, system: str | None = None, **kw) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        return self.chat(msgs, **kw)

    def complete_json(self, prompt: str, system: str | None = None, **kw):
        """要求模型输出 JSON，并容忍 ```json 围栏 / 前后废话。"""
        raw = self.complete(prompt, system, **kw)
        return extract_json(raw)


class NoLLM(BaseLLM):
    """离线模式：所有需要「生成」的地方都走抽取式 / 规则式兜底。"""

    name = "offline"

    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int | None = None) -> str:
        raise LLMUnavailable(
            "当前为离线模式。把 RAG_BASE_URL / RAG_MODEL / RAG_API_KEY 填进 .env 即可启用 LLM。"
        )


@dataclass
class OpenAICompatLLM(BaseLLM):
    """任何实现了 /chat/completions 的服务：OpenAI、DeepSeek、通义、Ollama、vLLM..."""

    base_url: str
    model: str
    api_key: str = ""
    timeout: int = 60

    name = "openai-compat"
    available = True

    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int | None = None) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens or SETTINGS.max_tokens,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:500]
            raise RuntimeError(f"LLM HTTP {e.code}: {detail}") from e
        return body["choices"][0]["message"]["content"].strip()


def extract_json(raw: str):
    """从模型输出里抠出第一个合法 JSON 对象/数组。"""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    for opener, closer in (("[", "]"), ("{", "}")):
        start = text.find(opener)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(text)):
            if text[i] == opener:
                depth += 1
            elif text[i] == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
    raise ValueError(f"无法解析 JSON: {raw[:200]}")


def get_llm(settings: Settings = SETTINGS) -> BaseLLM:
    if settings.llm_enabled:
        return OpenAICompatLLM(settings.base_url, settings.model, settings.api_key)
    return NoLLM()

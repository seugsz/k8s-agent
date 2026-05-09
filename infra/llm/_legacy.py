"""
infra/llm/_legacy.py — 旧 LLMClient / LLMConfig 兼容层

迁移期保留，让现有 `from infra.llm import LLMClient, LLMConfig` 继续工作。
所有新代码应使用 `LLMProvider` + `create_provider_for_role()`。

后续 PR 完成调用方迁移后删除此文件。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

import anthropic


@dataclass
class LLMConfig:
    """[Deprecated] 用 AnthropicConfig + create_provider_for_role 替代。"""
    model: str = "claude-opus-4-6"
    api_key: Optional[str] = None
    auth_token: Optional[str] = None
    base_url: Optional[str] = None

    @classmethod
    def from_env(cls, model: str = "claude-opus-4-6", **overrides) -> "LLMConfig":
        cfg = cls(
            model=model,
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
            auth_token=os.environ.get("ANTHROPIC_AUTH_TOKEN"),
            base_url=os.environ.get("ANTHROPIC_BASE_URL"),
        )
        for k, v in overrides.items():
            if v is not None and hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    def validate(self) -> None:
        if self.api_key and self.auth_token:
            raise ValueError(
                "api_key 和 auth_token 互斥，只能设置其中一个。\n"
                "  - 标准 Anthropic API → 使用 ANTHROPIC_API_KEY\n"
                "  - 内部代理 / 网关   → 使用 ANTHROPIC_AUTH_TOKEN"
            )
        if not self.api_key and not self.auth_token:
            raise ValueError(
                "未配置认证信息，请设置以下环境变量之一：\n"
                "  ANTHROPIC_API_KEY    — 标准 Anthropic API key\n"
                "  ANTHROPIC_AUTH_TOKEN — 代理 / 网关 Bearer token"
            )

    def summary(self) -> str:
        auth = (
            f"auth_token=***{self.auth_token[-4:]}" if self.auth_token
            else f"api_key=***{self.api_key[-4:]}" if self.api_key
            else "NO AUTH"
        )
        url = self.base_url or "https://api.anthropic.com (default)"
        return f"model={self.model}  {auth}  base_url={url}"


class LLMClient:
    """[Deprecated] 用 AnthropicProvider + create_provider_for_role 替代。"""

    def __init__(self, config: LLMConfig):
        config.validate()
        self.config = config
        self.model = config.model

        kwargs: dict[str, Any] = {}
        if config.api_key:
            kwargs["api_key"] = config.api_key
        if config.auth_token:
            kwargs["auth_token"] = config.auth_token
        if config.base_url:
            kwargs["base_url"] = config.base_url

        self._client = anthropic.Anthropic(**kwargs)

    def stream(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int = 8192,
        thinking: Optional[dict] = None,
    ):
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            tools=tools,
            messages=messages,
        )
        if thinking:
            kwargs["thinking"] = thinking
        return self._client.messages.stream(**kwargs)

    def create(
        self,
        *,
        system: str,
        messages: list[dict],
        max_tokens: int = 1024,
    ) -> anthropic.types.Message:
        return self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        )

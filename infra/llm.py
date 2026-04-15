"""
infra/llm.py — Claude API 客户端封装

抽象 Anthropic SDK 的调用细节，让 agent 层不直接依赖 SDK 具体实现。

认证方式（互斥，按优先级）:
  1. auth_token  → Authorization: Bearer <token>   适用于内部代理 / 网关
  2. api_key     → x-api-key: <key>                标准 Anthropic API

环境变量（优先级从高到低）:
  ANTHROPIC_AUTH_TOKEN   Bearer token（适用于代理/网关）
  ANTHROPIC_API_KEY      标准 API key
  ANTHROPIC_BASE_URL     自定义 endpoint（默认 https://api.anthropic.com）
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

import anthropic


@dataclass
class LLMConfig:
    """
    LLM 连接配置，集中管理所有认证和路由参数。

    使用 LLMConfig.from_env() 从环境变量构建，
    或直接传参覆盖（CLI 选项优先于环境变量）。
    """
    model: str = "claude-opus-4-6"
    api_key: Optional[str] = None       # x-api-key 认证（标准 API）
    auth_token: Optional[str] = None    # Bearer token 认证（代理/网关）
    base_url: Optional[str] = None      # 自定义 endpoint

    @classmethod
    def from_env(cls, model: str = "claude-opus-4-6", **overrides) -> "LLMConfig":
        """
        从环境变量读取配置，overrides 里的非 None 值会覆盖环境变量。

        优先级（高→低）:
          override 参数 > 环境变量 > 默认值
        """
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
        """
        校验配置合法性，不合法时抛出 ValueError。
        """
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
        """返回脱敏的配置摘要，用于日志和调试。"""
        auth = (
            f"auth_token=***{self.auth_token[-4:]}" if self.auth_token
            else f"api_key=***{self.api_key[-4:]}" if self.api_key
            else "NO AUTH"
        )
        url = self.base_url or "https://api.anthropic.com (default)"
        return f"model={self.model}  {auth}  base_url={url}"


class LLMClient:
    """
    薄封装层，包装 anthropic.Anthropic。

    agent 层只通过此类与 Claude 交互，
    便于测试时注入 mock 实现。
    """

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
        """
        返回 anthropic streaming context manager。
        调用方 with self.llm.stream(...) as stream: 使用。
        """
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
        """
        非流式同步调用，用于长期摘要等后台任务。
        """
        return self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        )

"""
infra/llm/factory.py — 按角色 + 环境变量构建 LLMProvider

环境变量约定（纯 env 驱动，不读配置文件）：

  K8S_AGENT_MAIN_PROVIDER       默认 "anthropic"
  K8S_AGENT_MAIN_MODEL          默认按 provider 自带

  K8S_AGENT_SUMMARIZER_PROVIDER 缺省回退到 main
  K8S_AGENT_SUMMARIZER_MODEL    缺省回退到 main 的 model

各 provider 自己的认证 env 保持原样（不重命名），如：
  Anthropic: ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / ANTHROPIC_BASE_URL
"""
from __future__ import annotations

import os
from typing import Literal, Optional

from infra.llm.protocol import LLMProvider
from infra.llm.providers.anthropic import AnthropicConfig, AnthropicProvider, DEFAULT_MODEL as ANTHROPIC_DEFAULT_MODEL

Role = Literal["main", "summarizer"]


def create_provider_for_role(
    role: Role,
    *,
    model_override: Optional[str] = None,
    api_key: Optional[str] = None,
    auth_token: Optional[str] = None,
    base_url: Optional[str] = None,
) -> LLMProvider:
    """
    按角色构建 LLMProvider。

    优先级（高 → 低）:
      1. 显式 kwargs (api_key/auth_token/base_url/model_override)
      2. K8S_AGENT_{ROLE}_PROVIDER / K8S_AGENT_{ROLE}_MODEL
      3. K8S_AGENT_MAIN_PROVIDER / K8S_AGENT_MAIN_MODEL（summarizer 回退到 main）
      4. provider 默认（anthropic）
      5. provider 各自的认证 env（如 ANTHROPIC_API_KEY）
    """
    role_upper = role.upper()

    provider_name = (
        os.environ.get(f"K8S_AGENT_{role_upper}_PROVIDER")
        or os.environ.get("K8S_AGENT_MAIN_PROVIDER")
        or "anthropic"
    )

    model = (
        model_override
        or os.environ.get(f"K8S_AGENT_{role_upper}_MODEL")
        or os.environ.get("K8S_AGENT_MAIN_MODEL")
        or _default_model(provider_name)
    )

    if provider_name == "anthropic":
        cfg = AnthropicConfig.from_env(
            model=model,
            api_key=api_key,
            auth_token=auth_token,
            base_url=base_url,
        )
        return AnthropicProvider(cfg)

    raise ValueError(
        f"Unknown LLM provider: {provider_name!r}. "
        f"Currently supported: 'anthropic'. "
        f"Set K8S_AGENT_{role_upper}_PROVIDER 或 K8S_AGENT_MAIN_PROVIDER."
    )


def _default_model(provider_name: str) -> str:
    if provider_name == "anthropic":
        return ANTHROPIC_DEFAULT_MODEL
    raise ValueError(f"No default model registered for provider: {provider_name!r}")

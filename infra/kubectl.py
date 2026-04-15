"""
infra/kubectl.py — kubectl subprocess 执行层

所有 kubectl 调用通过此模块，返回 ToolResult 值对象。
不包含任何业务逻辑或安全检查。
"""
import subprocess
import shlex
from typing import Optional

from core.models import ToolResult


def run_kubectl(command: str, timeout: int = 30) -> ToolResult:
    tokens = ["kubectl"] + shlex.split(command)
    try:
        r = subprocess.run(tokens, capture_output=True, text=True, timeout=timeout)
        return ToolResult(stdout=r.stdout, stderr=r.stderr, returncode=r.returncode)
    except subprocess.TimeoutExpired:
        return ToolResult(stdout="", stderr=f"Command timed out after {timeout}s.", returncode=-1)
    except FileNotFoundError:
        return ToolResult(stdout="", stderr="kubectl not found in PATH.", returncode=-1)
    except Exception as e:
        return ToolResult(stdout="", stderr=str(e), returncode=-1)


def run_kubectl_exec(
    pod: str,
    command: list[str],
    namespace: str = "default",
    container: Optional[str] = None,
    timeout: int = 30,
) -> ToolResult:
    tokens = ["kubectl", "exec", pod, "-n", namespace]
    if container:
        tokens += ["--container", container]
    tokens += ["--"] + command
    try:
        r = subprocess.run(tokens, capture_output=True, text=True, timeout=timeout)
        return ToolResult(stdout=r.stdout, stderr=r.stderr, returncode=r.returncode)
    except subprocess.TimeoutExpired:
        return ToolResult(stdout="", stderr=f"exec timed out after {timeout}s.", returncode=-1)
    except FileNotFoundError:
        return ToolResult(stdout="", stderr="kubectl not found in PATH.", returncode=-1)
    except Exception as e:
        return ToolResult(stdout="", stderr=str(e), returncode=-1)

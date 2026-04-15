"""
core/safety.py — Safety layer for kubectl commands.
Only allows read-only and safe operations; blocks destructive ones.
"""

import re
import shlex
from typing import Optional

# Verbs that are always safe (read-only or inspection)
ALLOWED_VERBS = {
    "get",
    "describe",
    "logs",
    "top",
    "exec",
    "explain",
    "version",
    "api-resources",
    "api-versions",
    "cluster-info",
    "config",  # only view sub-commands; sub-command check below
}

# Verbs that are always blocked, no exceptions
BLOCKED_VERBS = {
    "delete",
    "drain",
    "taint",
    "cordon",
    "uncordon",
    "replace",
    "patch",
    "edit",
    "set",
    "label",
    "annotate",
    "scale",
    "rollout",          # rollout restart / undo — destructive
    "expose",
    "run",              # creates resources
    "create",
    "apply",
    "diff",             # can trigger server-side apply; block for safety
    "wait",
    "debug",            # can modify / create ephemeral containers
    "attach",
    "port-forward",
    "proxy",
    "cp",               # file copy can leak data
    "auth",
}

# For `kubectl config`, only allow these sub-commands
ALLOWED_CONFIG_SUBCOMMANDS = {
    "view",
    "get-contexts",
    "current-context",
}

# Namespaces that are always protected (even for allowed verbs on mutating actions)
PROTECTED_NAMESPACES = {
    "kube-system",
    "kube-public",
    "kube-node-lease",
}


class SafetyError(Exception):
    """Raised when a command is rejected by the safety layer."""
    pass


def _parse_args(command: str) -> list[str]:
    """Split a shell command string into tokens safely."""
    try:
        return shlex.split(command)
    except ValueError as e:
        raise SafetyError(f"Cannot parse command: {e}") from e


def check_kubectl_command(command: str) -> None:
    """
    Validate a kubectl command string.
    Raises SafetyError with a human-readable reason if the command is not allowed.
    """
    tokens = _parse_args(command)

    if not tokens:
        raise SafetyError("Empty command.")

    # Strip leading 'kubectl' if present
    if tokens[0] == "kubectl":
        tokens = tokens[1:]

    if not tokens:
        raise SafetyError("No kubectl sub-command provided.")

    verb = tokens[0].lower()

    # Check hard-blocked verbs first
    if verb in BLOCKED_VERBS:
        raise SafetyError(
            f"Verb '{verb}' is not allowed. Only read-only operations are permitted."
        )

    # Check the verb is in the allowlist
    if verb not in ALLOWED_VERBS:
        raise SafetyError(
            f"Verb '{verb}' is not in the list of allowed verbs: {sorted(ALLOWED_VERBS)}."
        )

    # Special handling for `config`
    if verb == "config":
        if len(tokens) < 2 or tokens[1].lower() not in ALLOWED_CONFIG_SUBCOMMANDS:
            allowed = sorted(ALLOWED_CONFIG_SUBCOMMANDS)
            raise SafetyError(
                f"'kubectl config' is only allowed with sub-commands: {allowed}."
            )

    # Check for shell injection characters in any token
    _check_injection(command)


def check_exec_command(pod: str, namespace: str, exec_command: list[str]) -> None:
    """
    Validate a kubectl exec operation.
    Raises SafetyError if the target or command looks unsafe.
    """
    if not pod:
        raise SafetyError("Pod name must not be empty.")

    # Block exec into system namespaces
    if namespace in PROTECTED_NAMESPACES:
        raise SafetyError(
            f"exec into namespace '{namespace}' is not allowed (protected namespace)."
        )

    if not exec_command:
        raise SafetyError("exec_command must not be empty.")

    # Check for shell injection in exec_command tokens
    full = " ".join(exec_command)
    _check_injection(full)

    # Block commands that could exfiltrate secrets or escalate privileges
    BLOCKED_EXEC_PREFIXES = ("curl", "wget", "nc", "ncat", "python", "perl", "ruby", "sh", "bash", "ash", "zsh")
    first_cmd = exec_command[0].lstrip("/").split("/")[-1]  # basename
    if first_cmd in BLOCKED_EXEC_PREFIXES:
        raise SafetyError(
            f"exec command '{first_cmd}' is blocked for security reasons."
        )


def _check_injection(s: str) -> None:
    """Reject strings that contain shell meta-characters that could enable injection."""
    DANGEROUS = re.compile(r"[;&|`$<>]")
    if DANGEROUS.search(s):
        raise SafetyError(
            f"Command contains shell meta-characters which are not allowed: {s!r}"
        )

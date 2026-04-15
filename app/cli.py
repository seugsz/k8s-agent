"""
app/cli.py — 交互式 REPL + 单次查询 CLI

Modes:
  python -m app.cli                         # 新会话 REPL
  python -m app.cli --resume <session-id>   # 恢复会话 REPL
  python -m app.cli --list-sessions         # 列出所有会话
  python -m app.cli "查看所有 pod"           # 单次查询
"""

import sys
import click

from agent.loop import K8sAgent
from memory.session import SessionMemory
from observe.metrics import recorder

# ── ANSI helpers ───────────────────────────────────────────────────────────────

def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if sys.stdout.isatty() else text

def cyan(t):   return _c("36", t)
def green(t):  return _c("32", t)
def yellow(t): return _c("33", t)
def red(t):    return _c("31", t)
def bold(t):   return _c("1", t)
def dim(t):    return _c("2", t)

# ── REPL ───────────────────────────────────────────────────────────────────────

BANNER = """\
╔══════════════════════════════════════════════╗
║       K8s Agent  (Claude-powered)            ║
║  三层记忆 · ReAct · 分层架构 · 持久化会话    ║
║  输入问题开始对话，/help 查看可用命令         ║
╚══════════════════════════════════════════════╝
"""

HELP_TEXT = """\
可用命令:
  /reset       — 开始全新会话（旧会话保留磁盘）
  /memory      — 显示当前工作记忆
  /summary     — 显示长期摘要
  /session     — 显示 session ID 及统计
  /history     — 显示对话轮次
  /metrics     — 显示会话聚合指标
  /exit        — 退出（Ctrl-D / Ctrl-C 同效）
  /help        — 显示本帮助
"""


def _handle_special(cmd: str, agent: K8sAgent) -> bool:
    c = cmd.strip().lower()

    if c in ("/exit", "/quit"):
        click.echo(yellow(f"\n会话已保存 → {agent.session_id}\n再见！"))
        sys.exit(0)

    elif c == "/reset":
        new = K8sAgent.new_session(
            api_key=agent.llm._client.api_key,
            max_iterations=agent.max_iterations,
        )
        agent.__dict__.update(new.__dict__)
        click.echo(green(f"✓ 新会话: {agent.session_id}\n"))
        return True

    elif c == "/memory":
        wm = agent.mem.working_memory
        if not wm["resources"] and not wm.get("open_questions"):
            click.echo(dim("（工作记忆为空）\n"))
        else:
            click.echo(bold("\n─── 工作记忆 ───"))
            if wm.get("cluster_context"):
                click.echo(f"Cluster: {wm['cluster_context']}")
            for r in wm["resources"].values():
                click.echo(
                    f"\n  [{r['kind']}] {cyan(r['namespace'])}/{bold(r['name'])}"
                    f"  status={green(r['status']) if r['status'] else dim('?')}"
                )
                for e in r.get("key_events", [])[-3:]:
                    click.echo(f"    event: {e}")
                for ln in r.get("key_logs", [])[-3:]:
                    click.echo(f"    log  : {ln}")
                if r.get("notes"):
                    click.echo(f"    notes: {yellow(r['notes'])}")
            if wm.get("open_questions"):
                click.echo(bold("\n  ❓ 未解决问题:"))
                for q in wm["open_questions"]:
                    click.echo(f"    • {q}")
            click.echo()
        return True

    elif c == "/summary":
        s = agent.mem.long_term_summary
        click.echo(bold("\n─── 长期摘要 ───\n") + s + "\n" if s
                   else dim("（尚未生成长期摘要）\n"))
        return True

    elif c == "/session":
        m = agent.mem.to_dict()["metadata"]
        click.echo(
            f"\n{bold('Session ID')} : {cyan(agent.session_id)}\n"
            f"{'Model':<12}: {m['model']}\n"
            f"{'Turns':<12}: {m['turn_count']}\n"
            f"{'Created':<12}: {m['created_at']}\n"
            f"{'Cluster':<12}: {m.get('cluster_context', dim('unknown'))}\n"
        )
        return True

    elif c == "/history":
        click.echo(dim(f"当前会话已进行 {agent.turn_count} 轮对话。\n"))
        return True

    elif c == "/metrics":
        m = recorder.session_summary(agent.session_id)
        if not m:
            click.echo(dim("（暂无指标）\n"))
        else:
            click.echo(bold("\n─── 会话指标 ───"))
            click.echo(f"  对话轮次   : {m.get('turns', 0)}")
            click.echo(f"  平均耗时   : {m.get('avg_latency_s', 0):.2f}s / 轮")
            click.echo(f"  工具调用   : {m.get('tool_calls', 0)} 次")
            click.echo(f"  工具错误率 : {m.get('tool_error_rate', 0):.1%}")
            click.echo(f"  重试次数   : {m.get('tool_retries', 0)}")
            click.echo(f"  输入 token : {m.get('input_tokens', 0):,}")
            click.echo(f"  输出 token : {m.get('output_tokens', 0):,}")
            click.echo(f"  记忆更新   : {m.get('memory_updates', 0)} 次")
            click.echo(f"  长期摘要   : 触发 {m.get('summarizations', 0)} 次\n")
        return True

    elif c == "/help":
        click.echo(HELP_TEXT)
        return True

    return False


def run_repl(agent: K8sAgent) -> None:
    click.echo(cyan(BANNER))
    click.echo(dim(f"Session: {agent.session_id}  (~/.k8s-agent/sessions/)"))
    click.echo(dim("输入 /help 查看可用命令\n"))

    while True:
        try:
            user_input = input(bold("You> ")).strip()
        except (EOFError, KeyboardInterrupt):
            click.echo(yellow(f"\n会话已保存 → {agent.session_id}\n再见！"))
            break

        if not user_input:
            continue
        if user_input.startswith("/"):
            if not _handle_special(user_input, agent):
                click.echo(red(f"未知命令: {user_input}") + "  /help 查看帮助\n")
            continue

        click.echo(cyan("Agent> "), nl=False)
        try:
            for chunk in agent.chat_streaming(user_input):
                click.echo(chunk, nl=False)
                sys.stdout.flush()
        except KeyboardInterrupt:
            click.echo(yellow("\n[已中断]"))
        except Exception as e:
            click.echo(f"\n{red('[ERROR]')} {e}")
        finally:
            click.echo("\n")


# ── CLI entry point ────────────────────────────────────────────────────────────

@click.command(context_settings={"ignore_unknown_options": True})
@click.argument("query", required=False, default=None)
@click.option("--model", default="claude-opus-4-6", show_default=True)
@click.option("--max-iterations", default=20, show_default=True)
@click.option("--no-stream", is_flag=True, default=False)
@click.option("--api-key", envvar="ANTHROPIC_API_KEY", default=None,
              help="Anthropic API key（与 --auth-token 互斥）。")
@click.option("--auth-token", envvar="ANTHROPIC_AUTH_TOKEN", default=None,
              help="Bearer token，用于内部代理 / 网关（与 --api-key 互斥）。")
@click.option("--base-url", envvar="ANTHROPIC_BASE_URL", default=None,
              help="自定义 API endpoint，默认 https://api.anthropic.com。")
@click.option("--resume", "resume_id", default=None, metavar="SESSION_ID",
              help="Resume an existing session.")
@click.option("--list-sessions", "list_sessions", is_flag=True, default=False,
              help="List all saved sessions and exit.")
def main(query, model, max_iterations, no_stream,
         api_key, auth_token, base_url,
         resume_id, list_sessions):
    """K8s Agent — 自然语言 Kubernetes 助手（分层架构 · 三层持久记忆）"""

    if list_sessions:
        sessions = SessionMemory.list_sessions()
        if not sessions:
            click.echo("没有保存的会话。")
            return
        click.echo(f"\n{'SESSION ID':<38}  {'轮次':>4}  {'更新时间':<26}  CLUSTER")
        click.echo("─" * 88)
        for m in sessions:
            click.echo(
                f"{m.get('session_id','?'):<38}  "
                f"{m.get('turn_count',0):>4}  "
                f"{m.get('updated_at','?'):<26}  "
                f"{m.get('cluster_context','?')}"
            )
        click.echo()
        return

    if resume_id:
        try:
            agent = K8sAgent.resume_session(
                resume_id,
                api_key=api_key,
                auth_token=auth_token,
                base_url=base_url,
                max_iterations=max_iterations,
            )
            click.echo(green(f"✓ 已恢复会话 {resume_id}（{agent.turn_count} 轮历史）"))
        except FileNotFoundError as e:
            click.echo(red(f"[ERROR] {e}")); sys.exit(1)
    else:
        agent = K8sAgent.new_session(
            api_key=api_key,
            auth_token=auth_token,
            base_url=base_url,
            model=model,
            max_iterations=max_iterations,
        )

    if query:
        if no_stream:
            click.echo(agent.chat(query))
        else:
            for chunk in agent.chat_streaming(query):
                click.echo(chunk, nl=False)
                sys.stdout.flush()
            click.echo()
        click.echo(dim(f"\nSession saved → {agent.session_id}"))
        return

    run_repl(agent)


if __name__ == "__main__":
    main()

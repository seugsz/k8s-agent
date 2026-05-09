"""
app/cli.py — 交互式 REPL + 单次查询 CLI

Modes:
  python -m app.cli                         # 新会话 REPL
  python -m app.cli --resume <session-id>   # 恢复会话 REPL
  python -m app.cli --list-sessions         # 列出所有会话
  python -m app.cli "查看所有 pod"           # 单次查询

RAG management (need DASHSCOPE_API_KEY):
  python -m app.cli --ingest-k8s-docs /path/to/website  # 入库 K8s 官方文档
  python -m app.cli --ingest-session <session-id>       # 手动入库某个 session
  python -m app.cli --runbook stats                     # runbook 来源分布
  python -m app.cli --runbook list                      # 列出条目
  python -m app.cli --runbook clear                     # 清空（不可逆）
"""

from pathlib import Path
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


# ── RAG 管理子命令 ─────────────────────────────────────────────────────────────

def _require_retriever():
    """获取 retriever；未配置 DASHSCOPE_API_KEY 时打印错误并退出。"""
    from infra.retriever import create_retriever_if_enabled
    r = create_retriever_if_enabled()
    if r is None:
        click.echo(red("[ERROR] RAG 未启用"))
        click.echo(dim("请设置 DASHSCOPE_API_KEY 环境变量；"
                       "或检查 K8S_AGENT_RAG_DISABLED 是否被设为 true。"))
        sys.exit(1)
    return r


def _print_progress(done: int, total: int) -> None:
    bar_len = 30
    filled = int(bar_len * done / total) if total else 0
    bar = "█" * filled + "░" * (bar_len - filled)
    pct = (done / total * 100) if total else 0
    click.echo(f"\r  [{bar}] {done}/{total} ({pct:.1f}%)", nl=False)
    if done >= total:
        click.echo()  # 完成后换行


def _cmd_ingest_k8s_docs(repo_path: str) -> None:
    """扫描 kubernetes/website 仓库切片入库。"""
    from infra.retriever.ingest.k8s_docs import k8s_docs_to_documents
    retriever = _require_retriever()

    click.echo(cyan(f"扫描 {repo_path} ..."))
    docs = k8s_docs_to_documents(Path(repo_path))
    if not docs:
        click.echo(yellow("未找到可入库的 .md 文件（请确认是 kubernetes/website 仓库根目录）"))
        return

    click.echo(cyan(f"准备入库 {len(docs)} 条文档（embedding 计算中）..."))
    try:
        n = retriever.ingest(docs, progress=_print_progress)
    except Exception as e:
        click.echo()
        click.echo(red(f"[ERROR] 入库失败：{e}"))
        sys.exit(1)
    click.echo(green(f"✓ 入库完成：{n} 条"))
    click.echo(dim(f"  runbook 当前总数：{retriever.store.count()}"))


def _cmd_ingest_session(session_id: str) -> None:
    """手动入库指定 session 的工作记忆。"""
    from infra.retriever.ingest.session import session_to_documents
    retriever = _require_retriever()

    try:
        mem = SessionMemory.resume(session_id)
    except FileNotFoundError as e:
        click.echo(red(f"[ERROR] {e}"))
        sys.exit(1)

    docs = session_to_documents(mem)
    if not docs:
        click.echo(yellow(f"会话 {session_id} 中没有满足入库条件的资源"
                          f"（需 notes 非空 + status 非空）"))
        return

    click.echo(cyan(f"入库 {len(docs)} 条经验..."))
    try:
        n = retriever.ingest(docs, progress=_print_progress if len(docs) > 10 else None)
    except Exception as e:
        click.echo()
        click.echo(red(f"[ERROR] 入库失败：{e}"))
        sys.exit(1)
    click.echo(green(f"✓ 入库完成：{n} 条"))


def _cmd_runbook(action: str) -> None:
    retriever = _require_retriever()
    store = retriever.store

    if action == "stats":
        total = store.count()
        k8s_docs = store.count(source="k8s_docs")
        sess = store.count(source="session")
        click.echo()
        click.echo(f"  Runbook 路径: {retriever.config.db_path}")
        click.echo(f"  总条目数    : {total}")
        click.echo(f"    k8s_docs  : {k8s_docs}")
        click.echo(f"    session   : {sess}")
        click.echo()
        return

    if action == "list":
        docs = store.list_documents(limit=50)
        if not docs:
            click.echo("Runbook 是空的。")
            return
        click.echo()
        click.echo(f"{'ID':<18} {'SOURCE':<10} {'PREVIEW'}")
        click.echo("─" * 88)
        for d in docs:
            preview = d.text.replace("\n", " ")[:50]
            click.echo(f"{d.id:<18} {d.source:<10} {preview}")
        click.echo(dim(f"\n  共 {len(docs)} 条（最多显示 50；总数见 --runbook stats）"))
        return

    if action == "clear":
        n_before = store.count()
        if n_before == 0:
            click.echo("Runbook 已经是空的。")
            return
        click.confirm(red(f"确认清空 runbook 全部 {n_before} 条记录？此操作不可逆"),
                      abort=True)
        n = store.clear()
        click.echo(green(f"✓ 已删除 {n} 条记录"))
        return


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
@click.option("--ingest-k8s-docs", "ingest_k8s_docs",
              type=click.Path(exists=True, file_okay=False),
              default=None, metavar="WEBSITE_REPO",
              help="Ingest K8s docs from a kubernetes/website repo checkout (e.g. /path/to/website).")
@click.option("--ingest-session", "ingest_session_id",
              default=None, metavar="SESSION_ID",
              help="Ingest a specific session's working memory into the runbook.")
@click.option("--runbook", "runbook_action",
              type=click.Choice(["list", "stats", "clear"]),
              default=None,
              help="Manage runbook: list summary, stats counts, clear delete all.")
def main(query, model, max_iterations, no_stream,
         api_key, auth_token, base_url,
         resume_id, list_sessions,
         ingest_k8s_docs, ingest_session_id, runbook_action):
    """K8s Agent — 自然语言 Kubernetes 助手（分层架构 · 三层持久记忆 · RAG）"""

    if ingest_k8s_docs:
        _cmd_ingest_k8s_docs(ingest_k8s_docs)
        return
    if ingest_session_id:
        _cmd_ingest_session(ingest_session_id)
        return
    if runbook_action:
        _cmd_runbook(runbook_action)
        return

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

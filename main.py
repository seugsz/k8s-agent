"""
main.py — 顶层入口

CLI:   python main.py [QUERY] [--resume ID] [--list-sessions]
Server: python main.py serve [--host HOST] [--port PORT]
"""
import click
import sys
import os

# 确保包根目录在 sys.path
sys.path.insert(0, os.path.dirname(__file__))


@click.group(invoke_without_command=True)
@click.pass_context
@click.argument("query", required=False, default=None)
@click.option("--model", default="claude-opus-4-6", show_default=True)
@click.option("--max-iterations", default=20, show_default=True)
@click.option("--no-stream", is_flag=True, default=False)
@click.option("--api-key", envvar="ANTHROPIC_API_KEY", default=None)
@click.option("--auth-token", envvar="ANTHROPIC_AUTH_TOKEN", default=None)
@click.option("--base-url", envvar="ANTHROPIC_BASE_URL", default=None)
@click.option("--resume", "resume_id", default=None, metavar="SESSION_ID")
@click.option("--list-sessions", "list_sessions", is_flag=True, default=False)
def cli(ctx, query, model, max_iterations, no_stream,
        api_key, auth_token, base_url, resume_id, list_sessions):
    """K8s Agent — 自然语言 Kubernetes 助手"""
    if ctx.invoked_subcommand is None:
        from app.cli import main
        ctx.invoke(main, query=query, model=model, max_iterations=max_iterations,
                   no_stream=no_stream, api_key=api_key,
                   auth_token=auth_token, base_url=base_url,
                   resume_id=resume_id, list_sessions=list_sessions)


@cli.command()
@click.option("--host", default="0.0.0.0", show_default=True)
@click.option("--port", default=8080, show_default=True)
@click.option("--reload", is_flag=True, default=False)
def serve(host, port, reload):
    """启动 HTTP 服务模式"""
    import uvicorn
    uvicorn.run("app.server:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    cli()

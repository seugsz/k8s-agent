"""
infra/retriever/ingest/k8s_docs.py — K8s 官方文档入库

输入：用户先 `git clone https://github.com/kubernetes/website` 到本地，
传入仓库根路径，扫描 troubleshooting + kubectl reference 子目录。

切片策略：
  1. 剥离 hugo front-matter (---\n...\n---) 和 hugo shortcode ({{< ... >}})
  2. 按 H2/H3 切分，每段最大 500 token，不足 100 token 与上一段合并
  3. chunk 头部前置文件标题作为上下文
  4. doc.id = SHA256(rel_path + heading + chunk_idx)[:16]
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from infra.retriever.types import Document

# K8s docs 仓库结构对齐——只扫这些子目录（用户也可自己 grep 调整）
SCAN_PATHS = [
    "content/en/docs/tasks/debug",                  # debugging/troubleshooting
    "content/en/docs/reference/kubectl",            # kubectl reference
    "content/en/docs/reference/generated/kubectl",  # auto-generated kubectl docs
    "content/en/docs/concepts/workloads",           # pods/deployments/services 概念
]

# 粗略 token 估算：英文 ~4 字符/token
CHARS_PER_TOKEN = 4
MAX_CHUNK_TOKENS = 500
MIN_CHUNK_TOKENS = 100

# Hugo / Jekyll front-matter
_FRONT_MATTER_RE = re.compile(r"^---\n.*?\n---\n", re.DOTALL)
# Hugo shortcodes：{{< ... >}} 或 {{% ... %}}
_SHORTCODE_RE = re.compile(r"\{\{[<%].*?[>%]\}\}", re.DOTALL)
# 标题行（带 leading #）
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)$", re.MULTILINE)


@dataclass
class _Chunk:
    text: str
    heading: str  # 当前段所在的最深层 heading（"" 表示顶层）


def k8s_docs_to_documents(repo_root: Path) -> list[Document]:
    """
    扫描 kubernetes/website 仓库，把 SCAN_PATHS 下的 .md 文件切片入库。

    返回 Document 列表（embeddings 由调用方 Retriever.ingest 计算）。
    """
    repo_root = repo_root.expanduser().resolve()
    if not repo_root.is_dir():
        raise FileNotFoundError(f"仓库根目录不存在: {repo_root}")

    docs: list[Document] = []
    for sub in SCAN_PATHS:
        scan_dir = repo_root / sub
        if not scan_dir.is_dir():
            # 仓库结构可能略有差异；缺失的子目录跳过而非报错
            continue
        for md_path in scan_dir.rglob("*.md"):
            try:
                docs.extend(_process_md_file(md_path, repo_root))
            except Exception as e:
                # 单个文件失败不阻塞整体入库
                print(f"  ⚠ skip {md_path.relative_to(repo_root)}: {e}")
    return docs


# ── 内部 ────────────────────────────────────────────────────────────────────

def _process_md_file(md_path: Path, repo_root: Path) -> list[Document]:
    """处理单个 .md 文件：清洗 → 切片 → 构造 Document。"""
    raw = md_path.read_text(encoding="utf-8", errors="ignore")
    cleaned = _clean_markdown(raw)
    if not cleaned.strip():
        return []

    rel_path = md_path.relative_to(repo_root).as_posix()
    title = _extract_title(cleaned, rel_path)
    chunks = list(_chunk_by_heading(cleaned))

    docs: list[Document] = []
    for idx, chunk in enumerate(chunks):
        # 在每个 chunk 头部加文件标题作为上下文（让 embedding 模型能感知主题）
        text_with_ctx = f"# {title}\n\n## {chunk.heading}\n\n{chunk.text}" if chunk.heading else f"# {title}\n\n{chunk.text}"
        doc_id = hashlib.sha256(
            f"{rel_path}|{chunk.heading}|{idx}".encode("utf-8")
        ).hexdigest()[:16]
        url = _rel_path_to_url(rel_path)
        docs.append(Document(
            id=doc_id,
            text=text_with_ctx,
            source="k8s_docs",
            metadata={
                "rel_path": rel_path,
                "heading": chunk.heading or title,
                "url": url,
                "title": title,
            },
        ))
    return docs


def _clean_markdown(text: str) -> str:
    text = _FRONT_MATTER_RE.sub("", text, count=1)
    text = _SHORTCODE_RE.sub("", text)
    return text


def _extract_title(text: str, rel_path: str) -> str:
    """从首个 H1 提取标题；缺失时退回文件名。"""
    m = re.search(r"^#\s+(.+?)$", text, re.MULTILINE)
    if m:
        return m.group(1).strip()
    return Path(rel_path).stem.replace("-", " ").title()


def _chunk_by_heading(text: str) -> Iterable[_Chunk]:
    """
    按 H2/H3 切分。每段长度控制：
      - 超过 MAX_CHUNK_TOKENS → 按段落 (\n\n) 二次切分
      - 不足 MIN_CHUNK_TOKENS → 与下一段合并
    """
    # 按 H2 切分（H1 作为 title 已单独处理）
    sections = re.split(r"(?m)^##\s+", text)
    # 第一段是 H1 之前的 intro
    intro = sections[0].strip()
    chunks: list[_Chunk] = []

    if intro:
        # 去掉 H1 行
        intro_body = re.sub(r"^#\s+.+?\n", "", intro, count=1, flags=re.MULTILINE).strip()
        if intro_body:
            chunks.extend(_split_oversize_chunks(_Chunk(text=intro_body, heading="")))

    for section in sections[1:]:
        # section 第一行是 H2 标题
        lines = section.split("\n", 1)
        heading = lines[0].strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        if not body:
            continue
        chunks.extend(_split_oversize_chunks(_Chunk(text=body, heading=heading)))

    # 合并过短 chunk
    merged: list[_Chunk] = []
    for c in chunks:
        if (merged and _est_tokens(c.text) < MIN_CHUNK_TOKENS
                and _est_tokens(merged[-1].text) < MAX_CHUNK_TOKENS):
            merged[-1] = _Chunk(
                text=merged[-1].text + "\n\n" + c.text,
                heading=merged[-1].heading,
            )
        else:
            merged.append(c)

    yield from merged


def _split_oversize_chunks(chunk: _Chunk) -> list[_Chunk]:
    """超过 MAX_CHUNK_TOKENS 的段按段落二次切分。"""
    if _est_tokens(chunk.text) <= MAX_CHUNK_TOKENS:
        return [chunk]

    paragraphs = chunk.text.split("\n\n")
    out: list[_Chunk] = []
    buf: list[str] = []
    buf_size = 0
    for p in paragraphs:
        p_size = _est_tokens(p)
        if buf and buf_size + p_size > MAX_CHUNK_TOKENS:
            out.append(_Chunk(text="\n\n".join(buf), heading=chunk.heading))
            buf, buf_size = [p], p_size
        else:
            buf.append(p)
            buf_size += p_size
    if buf:
        out.append(_Chunk(text="\n\n".join(buf), heading=chunk.heading))
    return out


def _est_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def _rel_path_to_url(rel_path: str) -> str:
    """
    把仓库相对路径转换为 kubernetes.io URL。

    例: content/en/docs/tasks/debug/debug-pod.md
        → https://kubernetes.io/docs/tasks/debug/debug-pod/
    """
    p = Path(rel_path)
    # 剥掉 content/en 前缀
    parts = p.parts
    if len(parts) >= 2 and parts[0] == "content" and parts[1] == "en":
        parts = parts[2:]
    # 去掉 .md 后缀；index.md 视为目录本身
    last = parts[-1]
    if last in ("_index.md", "index.md"):
        parts = parts[:-1]
    elif last.endswith(".md"):
        parts = parts[:-1] + (last[:-3],)
    return "https://kubernetes.io/" + "/".join(parts) + "/"

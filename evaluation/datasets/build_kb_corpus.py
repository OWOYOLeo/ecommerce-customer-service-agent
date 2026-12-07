"""
组装检索评测用的知识库语料 evaluation/datasets/kb_corpus.json。

来源（每篇文档带 source 字段）：
  - default_kb：线上知识库启动时导入的 6 篇默认文档，直接取自 KnowledgeBase._load_default_docs，与线上一字不差
  - demo_docs：data/demo_docs 下的产品文档和故障排查手册（按二级标题拆成多篇）
  - handwritten：kb_docs_handwritten.json，自写的模拟电商帮助中心文档

用法：.venv/bin/python -m evaluation.datasets.build_kb_corpus
"""
import json
import pathlib
import re

from mcp.knowledge_base import KnowledgeBase

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def default_docs():
    captured = []
    fake = type("Capture", (), {"add_documents": lambda self, docs: captured.extend(docs)})()
    KnowledgeBase._load_default_docs(fake)
    return captured


def demo_docs():
    docs = json.loads((ROOT / "data" / "demo_docs" / "sample_knowledge.json").read_text(encoding="utf-8"))
    markdown = (ROOT / "data" / "demo_docs" / "troubleshooting.md").read_text(encoding="utf-8")
    for section in re.split(r"\n(?=## )", markdown):
        if not section.startswith("## "):
            continue
        title, _, body = section.partition("\n")
        text = re.sub(r"\s+", " ", body.replace("#", "")).strip()
        docs.append({"title": f"故障排查：{title[3:].strip()}", "content": text})
    return docs


def main():
    corpus = []
    for source, docs in (
        ("default_kb", default_docs()),
        ("demo_docs", demo_docs()),
        ("handwritten", json.loads((HERE / "kb_docs_handwritten.json").read_text(encoding="utf-8"))),
    ):
        for doc in docs:
            corpus.append({"title": doc["title"], "content": doc["content"], "source": source})
    titles = [doc["title"] for doc in corpus]
    assert len(titles) == len(set(titles)), "文档标题重复"
    out = HERE / "kb_corpus.json"
    out.write_text(json.dumps(corpus, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts = {s: sum(d["source"] == s for d in corpus) for s in ("default_kb", "demo_docs", "handwritten")}
    print(f"{out}: {len(corpus)} 篇 {counts}")


if __name__ == "__main__":
    main()

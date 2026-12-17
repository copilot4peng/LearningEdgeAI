"""只做本地文本和语法检查，不导入课程依赖，不运行任何实验。"""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    lessons = sorted(ROOT.glob("02.*/*.md"))
    docs = lessons + [ROOT / "阶段考核.md", ROOT / "README.md"]
    scripts = sorted((ROOT / "experiments").rglob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))
    if len(lessons) != 40:
        raise ValueError("专题课与实验项目合计应为 40 篇")
    for script in scripts:
        ast.parse(script.read_text(), filename=str(script))
    linked = set()
    for doc in docs:
        text = doc.read_text()
        if not text.strip() or text.count("```") % 2 or "待补充" in text or "TODO" in text:
            raise ValueError(f"空文档、占位或代码围栏未闭合 {doc}")
        if doc.name != "README.md":
            for term in ("前置知识", "学习目标", "```python", "```bash", "自测"):
                if term not in text:
                    raise ValueError(f"{doc} 缺少 {term}")
        prose = re.sub(r"```.*?```", "", text, flags=re.S)
        for url in re.findall(r"\]\((<[^>]+>|[^()\n]+)\)", prose):
            url = url.strip("<>").split("#")[0]
            if not url.startswith(("https://", "http://")) and not (doc.parent/url).exists():
                raise FileNotFoundError(f"{doc} 的链接无效 {url}")
        blocks = re.findall(r"文件 \[`([^`\n]+\.py)`\]\([^\n]+\)\s+```python\n(.*?)\n```", text, re.S)
        if len(blocks) != text.count("```python"):
            raise ValueError(f"有 Python 代码块缺少文件标注 {doc}")
        for name, content in blocks:
            file = ROOT / name
            ast.parse(content)
            if file.read_text().strip() != content.strip():
                raise ValueError(f"正文与源码不一致 {name}")
            linked.add(file)
        for name in re.findall(r"python3 ((?:experiments|scripts)/[\w/.]+\.py)", text):
            if not (ROOT / name).is_file():
                raise FileNotFoundError(name)
    uncovered = set((ROOT / "experiments").rglob("*.py")) - linked
    if uncovered:
        raise ValueError(f"未收录的课程脚本 {uncovered}")
    print(f"{len(docs)} 篇教材与导航，{len(scripts)} 个脚本，{len(linked)} 份正文源码一致")


if __name__ == "__main__":
    main()

"""静态核对课程文件和示例。不会导入第三方依赖或执行推理。"""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(doc: Path):
    text = doc.read_text()
    if not text.strip() or text.count("```") % 2:
        raise ValueError(f"空文档或围栏错误 {doc}")
    if any(s in text for s in ("TODO", "待补充")):
        raise ValueError(f"未完成的内容 {doc}")
    if doc.name != "README.md":
        for token in ("前置知识", "自测", "```bash", "<details>"):
            if token not in text:
                raise ValueError(f"{doc} 缺少 {token}")
    prose = re.sub(r"```.*?```", "", text, flags=re.S)
    for path in re.findall(r"\]\((<[^>]+>|[^()\n]+)\)", prose):
        path = path.strip("<>").split("#")[0]
        if not path.startswith(("https://", "http://")) and not (doc.parent/path).exists():
            raise FileNotFoundError(f"{doc} 链接损坏 {path}")
    for mod in re.findall(r"python3 -m (experiments[.\w]+)", text):
        if not (ROOT / (mod.replace(".", "/")+".py")).is_file():
            raise FileNotFoundError(mod)
    for p in re.findall(r"python3 (scripts/[\w.]+)", text):
        if not (ROOT/p).is_file():
            raise FileNotFoundError(p)
    blocks = re.findall(r"文件 \[`([^`\n]+\.(?:py|cpp))`\]\([^\n]+\)\s+```(?:python|cpp)\n(.*?)\n```", text, re.S)
    if len(blocks) != sum(text.count("```"+lang) for lang in ("cpp", "python")):
        raise ValueError(f"缺少源码标注 {doc}")
    for name, code in blocks:
        if (ROOT/name).read_text().strip() != code.strip():
            raise ValueError(f"正文与源码不同 {name}")
    return {ROOT/k for k, _ in blocks}


def main():
    lessons = sorted(ROOT.glob("03.*/*.md"))
    sections = [len(list(p.glob("*.md"))) for p in sorted(ROOT.glob("03.*"))]
    if sections != [8, 10, 9, 8, 3]:
        raise ValueError(sections)
    docs = lessons + [ROOT/"阶段考核.md", ROOT/"README.md"]
    included = set()
    for doc in docs:
        included.update(check(doc))
    files = sorted((ROOT/"experiments").rglob("*.py")) + sorted((ROOT/"scripts").glob("*.py"))
    for path in files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("experiments."):
                module = ROOT / (n.module.replace(".", "/")+".py")
                if not module.is_file():
                    raise FileNotFoundError(module)
    missing = set(files + list((ROOT/"experiments").rglob("*.cpp"))) - included - {Path(__file__).resolve()}
    if missing:
        raise ValueError(f"没有在文档中收录 {missing}")
    print(f"各组 {sections}，共 {len(docs)} 份 Markdown、{len(files)} 份 Python，{len(included)} 份正文源码一致")


if __name__ == "__main__":
    main()

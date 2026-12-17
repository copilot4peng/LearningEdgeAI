"""只读取 A、B、C 产物。检查是否来自同一组实验。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def verify(file, expected):
    if sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f"文件摘要不一致 {file}")


def check(args):
    a = read(args.a/"manifest.json")
    b = read(args.b/"timing.json")
    c = read(args.c/"metrics.json")
    verify(args.a/a["model"], a["model_sha256"])
    if b["model_sha256"] != a["model_sha256"]:
        raise ValueError("A、B 的模型摘要不同")
    cases = {item["sha256"]: item["file"] for item in a["cases"]}
    if b["case_sha256"] not in cases:
        raise ValueError("B 没有使用 A 记录的样本")
    verify(args.a/cases[b["case_sha256"]], b["case_sha256"])
    verify(args.b/"outputs.npz", b["archive_sha256"])
    if c["metadata"] != b:
        raise ValueError("C 使用的结果与当前 B 不同")
    names = {row["name"] for row in b["records"]}
    if names != set(c["stats"]):
        raise ValueError("报告后端列表与实际输出不一致")
    for path in (args.c/"report.md", args.c/"error.png"):
        if not path.stat().st_size:
            raise ValueError(f"空文件 {path}")
    for name, values in c["stats"].items():
        print(name, "最大差", values["maximum"], "翻转样本", values["flipped"])
    print("未覆盖项", b["skipped"])
    missing = set(args.require) - names
    if missing:
        raise ValueError(f"指定的对照缺失 {sorted(missing)}")
    if not c["ok"] or not all(v["numeric_ok"] and v["decision_ok"] for v in c["stats"].values()):
        raise ValueError("存在需要排查的误差，请结合报告复盘")
    print("文件关联与所选对照通过。业务正确性和设备部署仍需独立证据。")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in "abc":
        p.add_argument("--"+key, type=Path, default=Path("runs/demo_"+key))
    p.add_argument("--require", nargs="+", default=["torch_cpu", "ort_cpu"])
    try:
        check(p.parse_args())
    except (OSError, ValueError, KeyError) as error:
        p.error(str(error))

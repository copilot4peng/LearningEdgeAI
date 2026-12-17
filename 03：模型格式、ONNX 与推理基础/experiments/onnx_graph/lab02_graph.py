from collections import defaultdict
from experiments.common import build

g = build(expose=True).graph
origin = {v.name: "外部输入" for v in g.input}
origin.update({v.name: "图内初值" for v in g.initializer})
users = defaultdict(list)
for index, node in enumerate(g.node):
    title = node.name or f"{node.op_type}_{index}"
    for key in node.input:
        if not key:  # 某些算子可用空串表示省略的可选槽位
            continue
        if key not in origin:
            raise ValueError(f"未定义输入 {key} → {title}")
        users[key].append(title)
    for key in filter(bool, node.output):
        if key in origin:
            raise ValueError(f"重复定义 {key}")
        origin[key] = title
for item in g.output:
    if item.name not in origin:
        raise ValueError(f"出口没有来源 {item.name}")
    users[item.name].append("图出口")
for key, producer in origin.items():
    print(producer, "→", key, "→", users[key])

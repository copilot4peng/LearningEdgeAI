import json
from collections import Counter
from pathlib import Path
import onnxruntime as ort
from experiments.common import X, folder, make_session

options = ort.SessionOptions()
options.enable_profiling = True
options.profile_file_prefix = str(folder("profile") / "ort")
order = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
         if p in ort.get_available_providers()]
try:
    session = make_session(providers=order, options=options)
except Exception as exc:
    print("优先提供程序不可用，改做 CPU 分析", exc)
    session = make_session(options=options)
print("登记", session.get_providers())
for _ in range(20):
    session.run(None, {"x": X})
file = Path(session.end_profiling())
events = json.loads(file.read_text())
counts, times = Counter(), Counter()
for event in events:
    args = event.get("args", {})
    if event.get("cat") != "Node" or not args.get("provider"):
        continue
    key = (args["provider"], args.get("op_name", event.get("name", "?")))
    counts[key] += 1
    times[key] += event.get("dur", 0)
for key, duration in times.most_common(10):
    print(key, "事件次数", counts[key], "累计事件微秒", duration)
if not counts:
    print("未找到含 provider 的节点事件，请查看原始字段")
print("性能记录", file)

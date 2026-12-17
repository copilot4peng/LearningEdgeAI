import onnx
import numpy as np
from experiments.common import X, build, reference, make_session, folder

model = build()
model.producer_name = "edge-course"
onnx.helper.set_model_props(model, {"feature_order": "length,width", "unit": "mm"})
data = model.SerializeToString()
copy = onnx.load_model_from_string(data)
file = folder("exchange") / "two.onnx"
onnx.save(copy, file)
restored = onnx.load(file)
onnx.checker.check_model(restored)
print("字节数", len(data), "生产者", restored.producer_name)
print("说明", {p.key: p.value for p in restored.metadata_props})
y = make_session(restored).run(None, {"x": X})[0]
print("结果", y)
np.testing.assert_allclose(y, reference(X))

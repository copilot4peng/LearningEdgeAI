#include <onnxruntime_cxx_api.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "请传入 two.onnx 路径\n";
        return 2;
    }
    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "edge03");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        Ort::Session session(env, argv[1], opts);
        if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
            throw std::runtime_error("本例要求一个输入和一个输出");
        Ort::AllocatorWithDefaultOptions allocator;
        auto in = session.GetInputNameAllocated(0, allocator);
        auto out = session.GetOutputNameAllocated(0, allocator);
        const char* inputs[] = {in.get()};
        const char* outputs[] = {out.get()};
        std::array<float, 4> data{2.f, 1.f, -1.f, 3.f};
        const std::array<int64_t, 2> shape{2, 2};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        // 此重载包装 data 的外部缓冲，Run 完成前不可销毁或移动它
        auto x = Ort::Value::CreateTensor<float>(memory, data.data(), data.size(),
                                                 shape.data(), shape.size());
        auto result = session.Run(Ort::RunOptions{nullptr}, inputs, &x, 1, outputs, 1);
        auto& y = result.at(0);
        auto info = y.GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            info.GetShape() != std::vector<int64_t>{2, 2})
            throw std::runtime_error("输出规格不符");
        auto values = y.GetTensorData<float>();
        const std::array<float, 4> ref{4.5f, 0.f, 5.5f, 3.5f};
        std::cout << inputs[0] << " -> " << outputs[0] << '\n';
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(values[i]) || std::abs(values[i] - ref[i]) > 1e-5f)
                throw std::runtime_error("结果未通过手算对照");
            std::cout << values[i] << ((i % 2) ? '\n' : ' ');
        }
    } catch (const std::exception& e) {
        std::cerr << "推理失败 " << e.what() << '\n';
        return 1;
    }
    return 0;
}

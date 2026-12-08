# LearningEdgeAI

A practical roadmap for becoming an **Edge AI Deployment Engineer**: someone who
turns trained models into reliable applications that run on devices with limited
compute, memory, power, and connectivity.

## What to learn

Follow the stages in order. A beginner can use this as a 12–16 week part-time
plan; spend longer on any stage that is new to you. You do not need to buy a
device to start: a laptop running Linux or a Linux virtual machine can stand in
for an edge CPU. Later, repeat the deployment on a Raspberry Pi, NVIDIA Jetson,
or another device you have access to.

1. **Programming and systems foundations (weeks 1–3).** Learn Python, Git,
   Linux command-line tools, virtual environments, and basic networking. Become
   comfortable reading logs, inspecting CPU and memory usage, and packaging an
   application. Learn enough C/C++ to understand and troubleshoot native
   libraries.
   - Practice: build a Python command-line program that reads an image, logs
     errors, and runs in a clean virtual environment.
2. **Machine learning fundamentals (weeks 3–5).** Learn training versus
   inference, classification and detection, tensors, preprocessing,
   postprocessing, and evaluation metrics. Use a pretrained model first;
   training a model from scratch is not required for deployment.
   - Practice: run image classification on a small labeled set and record
     accuracy and per-image predictions.
3. **Run a model on the edge (weeks 5–7).** Learn to export a model to a
   portable format such as ONNX, choose a runtime supported by your target, and
   match the model's input shape, data type, normalization, and output
   interpretation. Start with CPU inference before trying an accelerator.
   - Practice: run the same model with ONNX Runtime on your laptop. Compare its
     predictions with the original framework on the same inputs.
4. **Optimize and measure (weeks 7–9).** Learn quantization, model size,
   hardware acceleration, batching, and the trade-offs between accuracy,
   latency, memory, and power. Check operator and device support before choosing
   a runtime or accelerator.
   - Practice: compare a floating-point model with a quantized version on the
     same labeled data. Report accuracy, model size, memory use, and median and
     95th-percentile end-to-end latency, including preprocessing and
     postprocessing. Warm up the model, state the device and runtime, and
     measure power only if you have suitable tools.
5. **Ship and operate (weeks 9–12).** Learn dependency management, cross-platform
   builds, device resource limits, logging, monitoring, and safe updates. Design
   for intermittent connectivity, failed inputs, and restarts. Protect device
   credentials and consider privacy when handling images or other sensor data.
   - Practice: package your inference application with pinned dependencies,
     document installation and startup, and test offline operation, an invalid
     input, and recovery after a restart. Describe how to roll back an update.

## Capstone project (weeks 12–16)

Build an offline image classifier for a laptop or an accessible edge device.
Use a pretrained model and a small labeled test set. Your project should:

- Explain the target device, use case, setup, and how to reproduce inference.
- Include preprocessing and postprocessing, and validate predictions against
  the original model.
- Compare baseline and optimized models using the measurements above, and
  explain which version you would deploy and why.
- Handle bad inputs, record useful logs without exposing private data, and
  document an update and rollback procedure.

Put the code, a short architecture diagram, benchmark results, and lessons
learned in a portfolio repository. If you have an edge device, rerun the
measurements on it and explain any differences from your laptop.

## Learning resources

- [Python tutorial](https://docs.python.org/3/tutorial/) and
  [Git book](https://git-scm.com/book/en/v2)
- [PyTorch tutorials](https://pytorch.org/tutorials/) for ML and model inference
- [ONNX Runtime documentation](https://onnxruntime.ai/docs/) for inference and
  quantization
- [TensorFlow Lite guide](https://www.tensorflow.org/lite/guide) for another
  edge deployment ecosystem
- [NVIDIA Jetson documentation](https://docs.nvidia.com/jetson/) and
  [Raspberry Pi documentation](https://www.raspberrypi.com/documentation/) for
  device-specific setup

## Preparing for a role

Practice explaining the complete path from a model to a device: runtime and
hardware selection, input/output correctness, benchmarking, optimization, and
deployment trade-offs. Use your capstone to demonstrate debugging, reproducible
measurements, and operational thinking, then look for roles involving edge
inference, embedded ML, or ML deployment.
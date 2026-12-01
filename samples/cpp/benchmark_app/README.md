# Benchmark C++ Tool

This page demonstrates how to use the Benchmark C++ Tool to estimate deep learning inference performance on supported devices.

> **NOTE**: This page describes usage of the C++ implementation of the Benchmark Tool. For the Python implementation, refer to the [Benchmark Python Tool](https://docs.openvino.ai/2026/get-started/learn-openvino/openvino-samples/benchmark-tool.html) page. The Python version is recommended for benchmarking models that will be used in Python applications, and the C++ version is recommended for benchmarking models that will be used in C++ applications. Both tools have a similar command interface and backend.

For more detailed information on how this sample works, check the dedicated [article](https://docs.openvino.ai/2026/get-started/learn-openvino/openvino-samples/benchmark-tool.html)

## Requriements

To use the C++ benchmark_app, you must first build it following the [Build the Sample Applications](https://docs.openvino.ai/2026/get-started/learn-openvino/openvino-samples.html) instructions and then set up paths and environment variables by following the [Get Ready for Running the Sample Applications](https://docs.openvino.ai/2026/get-started/learn-openvino/openvino-samples/get-started-demos.html) instructions. Navigate to the directory where the benchmark_app C++ sample binary was built.

> **NOTE**: If you installed OpenVINO Runtime using PyPI or Anaconda Cloud, only the [Benchmark Python Tool](https://docs.openvino.ai/2026/get-started/learn-openvino/openvino-samples/benchmark-tool.html) is available, and you should follow the usage instructions on that page instead.

The benchmarking application works with models in the OpenVINO IR, TensorFlow, TensorFlow Lite, PaddlePaddle, PyTorch and ONNX formats. If you need it, OpenVINO also allows you to [convert your models](https://docs.openvino.ai/2026/documentation/openvino-workflow/model-preparation/convert-model-to-ir.html).

## AI-generated CPU kernels (aikernelgen, experimental)

The following options set the internal CPU plugin `AIKERNELGEN_*` properties (`-d CPU` only):

```
    -aikernelgen <OFF|TEMPLATE|ASYNC|AGENT>  Mode (default OFF): int8 MLP chains (v1) and float models (v2 plan).
    -aikernelgen_cache <dir>                 Kernel cache directory (AIKERNELGEN_CACHE_DIR).
    -aikernelgen_home <dir>                  Root of the ovaikg bridge package (AIKERNELGEN_HOME).
    -aikernelgen_python <exe>                Python executable that runs the bridge (AIKERNELGEN_PYTHON).
    -aikernelgen_granularity <STITCHED|PER_KERNEL>  One kernel for the whole graph (default) or one per fused group.
    -aikernelgen_requant <tflite|float>      Requantization of the generated int8 kernels (AIKERNELGEN_REQUANT).
    -aikernelgen_compare_all                 Compare stock, STITCHED and PER_KERNEL in one table.
    -aikernelgen_json <file>                 Write the comparison block as one JSON object.
```

When the mode is not `OFF`, benchmark_app compiles the same model again with `AIKERNELGEN_MODE=OFF` after the
measurement. It then prints a comparison block containing:

* the inference precision, batch, threads, streams and the CPU affinity mask of the process;
* interleaved synchronous latency (median/min/avg/p99) for the stock and aikernelgen paths, and the speedup;
* output differences on the same inputs for all variants, per output:
  * int8 models: maximum absolute difference in LSB on the benchmark inputs, two extreme inputs and 1000 random inputs;
  * float models: 100 input sets drawn uniformly from [-1, 1) (mt19937, seed 42), independent of the [0, 255] fill
    used for the timed benchmark. Reported metrics are the maximum absolute difference `max|a-b|`, the maximum
    relative difference `max(|a-b| / max(|b|, 1e-6))`, the global relative difference `max|a-b| / max|b|` and, for
    2-D outputs `[rows, classes > 1]`, the top-1 agreement rate. Each aikernelgen variant is compared with stock at the
    same precision hint and, when the hint is not `f32`, with an additional stock `f32` compile (accuracy only, not timed);
* the granularity and the number of `AiKernelGen` nodes (and other node types) in the runtime graph. A variant that
  fell back to the stock path is marked as `fallback` and is still measured;
* the kernel source and the standalone kernel latency of each kernel, taken from `<kernel_dir>/meta.json`.

With `-aikernelgen_compare_all`, the table covers stock, `STITCHED` and `PER_KERNEL` (measured in interleaved rounds) and
also reports the output difference of `PER_KERNEL` vs `STITCHED`. Use `-infer_precision`, `-nthreads` and `-shape` as
usual; they apply to every variant.

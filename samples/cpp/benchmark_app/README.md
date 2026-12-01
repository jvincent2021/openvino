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
    -aikernelgen <OFF|TEMPLATE|ASYNC|AGENT>  Mode for int8 MLP chains (default OFF).
    -aikernelgen_cache <dir>                 Kernel cache directory (AIKERNELGEN_CACHE_DIR).
    -aikernelgen_home <dir>                  Root of the ovaikg bridge package (AIKERNELGEN_HOME).
    -aikernelgen_python <exe>                Python executable that runs the bridge (AIKERNELGEN_PYTHON).
    -aikernelgen_granularity <STITCHED|PER_KERNEL>  One kernel per chain (default) or one per FC layer + Softmax.
    -aikernelgen_requant <tflite|float>      Requantization of the generated kernels (AIKERNELGEN_REQUANT).
    -aikernelgen_compare_all                 Compare stock, STITCHED and PER_KERNEL in one table.
```

When the mode is not `OFF`, benchmark_app compiles the same model again with `AIKERNELGEN_MODE=OFF` after the
measurement. It then prints a comparison block containing:

* interleaved synchronous latency (median/min/avg) for the stock and aikernelgen paths, and the speedup;
* the maximum absolute output difference on the benchmark inputs. For int8 models, the check also uses extreme and random inputs;
* the granularity and the number of `AiKernelGen` nodes in the runtime graph. If the graph fell back to the stock path, no comparison is made;
* the kernel source and the standalone kernel latency of each kernel, taken from `<kernel_dir>/meta.json`.

With `-aikernelgen_compare_all`, the table covers stock, `STITCHED` and `PER_KERNEL` (measured in interleaved rounds) and
also reports the output difference of `PER_KERNEL` vs `STITCHED`.

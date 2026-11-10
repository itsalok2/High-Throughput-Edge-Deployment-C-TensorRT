# NVIDIA TensorRT Official Development Base Image
FROM nvcr.io/nvidia/tensorrt:24.01-py3

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace

# Install essential system tools and CMake 3.20+
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    ninja-build \
    libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python tools for ONNX export and Graph Surgery
RUN pip install --no-cache-dir \
    ultralytics \
    onnx \
    onnxsim \
    onnx_graphsurgeon

# Copy repository source code into container
COPY . /workspace/tensorrt-zero-copy-engine
WORKDIR /workspace/tensorrt-zero-copy-engine

# Build project with CMake & Ninja
RUN mkdir -p build && cd build && \
    cmake -G Ninja -DCMAKE_BUILD_TYPE=Release .. && \
    ninja

CMD ["/bin/bash"]

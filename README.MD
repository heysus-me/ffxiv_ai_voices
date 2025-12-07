# Requirements
1. Python 3.12: https://www.python.org/downloads/release/python-3120/
2. CUDA 12.1: https://developer.nvidia.com/cuda-12-1-0-download-archive
3. CUNND 9.1: https://developer.nvidia.com/cudnn-9-1-1-download-archive

# Notes
I had to modify the onnxruntime_gpu packaga to hardcode the "CUDAExecutioner", for whatever reason it just wouldn't use the GPU.

# Mamba Environment Configuration

## 1. Mamba Dependencies Overview
Mamba primarily relies on two libraries: `causal_conv1d` and `mamba-ssm`. Normally, installing `mamba-ssm` should automatically install the corresponding version of `causal_conv1d`. However, in practice, successfully installing via `pip install mamba-ssm` has a low success rate, requiring a step-by-step installation approach.

## 2. Prerequisites and Common Issues
Mamba depends on PyTorch and CUDA. Ensure PyTorch is successfully installed before proceeding. The typical installation sequence found online is:
- torch (for CUDA 11.8+ versions)
- packaging
- causal_conv1d
- mamba-ssm

The latter two libraries are usually installed by first git cloning and then compiling. Reference: [Mamba Environment Installation: Solutions for causal-conv1d and mamba-ssm Errors](https://blog.csdn.net/leonardotu/article/details/136386581)

This method can install higher versions of Mamba (Python ≥ 3.8, torch ≥ 2.0). Generally, if you only need to use the Mamba module, this solution should work. However, in our mamba+GCN code, this installation method causes in-place operation errors (some variables requiring gradient computation are modified in-place). Online solutions typically indicate that such errors can only be resolved by changing the torch version.

## 3. Compatible Environment Specification
After multiple attempts, we determined that our mamba+GCN code can only run under Python 3.7 and torch < 2.0. However, the highest CUDA version supported by torch 1.x is 11.7, which doesn't meet Mamba's requirements (although the currently updated Mamba GitHub page states support for CUDA 11.6+, according to their released files, it currently only supports CUDA 11.8 and 12.2). Therefore, we adopted the approach of directly downloading .whl files for installation.

## 4. Wheel File Downloads
Mamba wheel file download address: [Releases · state-spaces/mamba · GitHub](https://github.com/state-spaces/mamba/releases)

Causal_conv1d wheel file download address: [Releases · Dao-AILab/causal-conv1d (github.com)](https://github.com/Dao-AILab/causal-conv1d/releases)

Download according to your CUDA version, Python version, torch version, and required Mamba and causal_conv1d versions. There are corresponding relationships between Mamba and causal_conv1d versions (specific correspondences unknown). Each version has two types: abiFALSE and abiTRUE (specific differences unclear), but several successful attempts used the FALSE version.

## 5. Step-by-Step Installation Guide

### Required Environment Specifications:
- Python = 3.7
- pytorch-lightning = 1.9.5 (2.x version has different train/validation/test loop function naming conventions than 1.x; current code uses 1.x version)
- CUDA = 11.8
- torch = 1.13.1 (compatible with CUDA 11.7)
- mamba = 1.1.1
- causal_conv1d = 1.0.0

Other libraries can be installed via `pip install` as needed; no specific version requirements have been identified yet.

### Installation Sequence:

1. **Install CUDA 11.8 on the server**
   - Use `nvcc -V` to check current CUDA version
   - Switch if inconsistent

2. **Create conda environment with Python 3.7**
   ```bash
   conda create -n mamba_env python=3.7
   conda activate mamba_env
   ```

3. **Install torch 1.13.1**
   ```bash
   pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu117
   ```
   - `import torch; print(torch.version.cuda)` will output 11.7
   - `nvcc -V` in terminal will output 11.8
   - This inconsistency doesn't affect usage

4. **Download specific wheel files:**
   - `causal_conv1d-1.0.0+cu118torch1.13cxx11abiFALSE-cp37-cp37m-linux_x86_64.whl`
   - `mamba_ssm-1.1.1+cu118torch1.13cxx11abiFALSE-cp37-cp37m-linux_x86_64.whl`
   
   Upload to server (can probably use wget directly, but untested). Version accuracy is crucial!

5. **Install Mamba wheel**
   ```bash
   pip install mamba_ssm-xxxx.whl
   ```
   - Should install successfully if no errors
   - Will show causal_conv1d installed, but version 1.2.0
   - Verify: `import selective_scan_cuda` in Python file
   - This library is essential since other Mamba functions can be obtained from source code, but this library is compiled from C++ code into a .so file

6. **Install causal_conv1d wheel**
   ```bash
   pip install causal_conv1d-xxxx.whl
   ```
   - Successful installation will show uninstalling causal_conv1d 1.2.0 and installing 1.0.0
   - Verify: `import causal_conv1d_cuda` in Python file
   - This `_cuda` library is also compiled from C++ code

7. **Install PyG library for graph convolutions**
   ```bash
   pip install torch_geometric
   ```
   - No specific PyG version required if torch version is correct

8. **Install pytorch-lightning 1.9.5**
   ```bash
   pip install pytorch-lightning==1.9.5
   ```

9. **Install other dependency libraries**
   ```bash
   pip install h5py pandas einops transformers tqdm
   ```
   - Install whatever is missing when running the code

10. **Manual code fix required after installation**
    - Error: wrong number of parameters passed to `causal_conv1d_cuda.causal_conv1d_fwd` (needs 4 but given 5)
    - Locate `mamba_ssm/ops/selective_scan_interface.py`
    - Find `MambaInnerFn` class
    - In its forward and backward functions, locate calls to `causal_conv1d_cuda`
    - Remove the `None` parameters
    - Ensure forward function has 4 parameters, backward has 5 parameters

## 6. Alternative Solutions

### Using Reference Implementation
If `causal_conv1d_cuda` and `selective_scan_cuda` cannot be installed:
- Comment out code referencing these libraries in `causal_conv1d_interface.py` and `selective_scan_interface.py`
- Change corresponding fn functions to call ref versions instead
- Authors claim ref and cuda versions have no major differences, but ref is slower
- Actual attempts encountered memory explosion issues

### Docker Solution
Someone created a Docker image with pre-installed:
- mamba-ssm 1.1.1
- causal_conv1d 1.1.1  
- torch 1.13

DockerHub repository: [https://hub.docker.com/repository/docker/kom4cr0/cuda11.7-pytorch1.13-mamba1.1.1/general](https://hub.docker.com/repository/docker/kom4cr0/cuda11.7-pytorch1.13-mamba1.1.1/general)

```bash
docker pull kom4cr0/cuda11.7-pytorch1.13-mamba1.1.1:1.1.1
```
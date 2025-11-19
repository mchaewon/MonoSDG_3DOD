# # =============================
# # MonoWAD + Single-DGOD Docker (path-synced)
# # =============================
# FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

# ENV DEBIAN_FRONTEND=noninteractive
# RUN apt-get update && apt-get install -y \
#     git wget curl vim build-essential cmake \
#     python3 python3-pip python3-dev python3-setuptools \
#     libgl1-mesa-glx libglib2.0-0 && \
#     rm -rf /var/lib/apt/lists/*

# # Python 기본 세팅
# RUN ln -s /usr/bin/python3 /usr/bin/python
# RUN pip install --upgrade pip

# # Torch 2.0.1 + cu118
# RUN pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 torchaudio==2.0.2 \
#     --index-url https://download.pytorch.org/whl/cu118

# # 나머지 dependencies
# RUN pip install \
#     matplotlib numba fire einops scikit-image opencv-python easydict tqdm \
#     tensorboard==2.15.1 numpy==1.26.4 scipy msgpack cython cffi

# # 🧩 작업 디렉토리를 실제 경로와 동일하게 지정
# WORKDIR /moon/MonoSDG_3DOD

# # 코드 전체 복사
# COPY . /home/knuvi/Desktop/moon/MonoSDG_3DOD

# # (선택) DCN/IOU3D 빌드
# RUN bash -c '\
# if [ -d "visualDet3D/networks/lib/ops/dcn" ]; then \
#   cd visualDet3D/networks/lib/ops/dcn && sh make.sh && cd -; \
# fi; \
# if [ -d "visualDet3D/networks/lib/ops/iou3d" ]; then \
#   cd visualDet3D/networks/lib/ops/iou3d && sh make.sh && cd -; \
# fi'

# # 환경 변수 세팅
# ENV PYTHONPATH="/home/knuvi/Desktop/moon/MonoSDG_3DOD"
# ENV CUDA_HOME="/usr/local/cuda"
# ENV PATH="/usr/local/cuda/bin:${PATH}"
# ENV LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

# # 컨테이너 들어가면 자동으로 같은 경로에서 bash 시작
# CMD ["/bin/bash"]


FROM nvidia/cuda:11.1.1-cudnn8-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive

# 기본 패키지 설치
RUN apt-get update && apt-get install -y \
    git wget curl vim build-essential cmake \
    libgl1-mesa-glx libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Miniconda 설치
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh && \
    bash miniconda.sh -b -p /opt/conda && rm miniconda.sh

ENV PATH="/opt/conda/bin:${PATH}"

RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# Python 3.7 환경 생성
RUN conda create -y -n mono python=3.7
RUN echo "source activate mono" >> ~/.bashrc
ENV CONDA_DEFAULT_ENV=mono
ENV PATH="/opt/conda/envs/mono/bin:${PATH}"

# PyTorch 1.10 + cu111 설치
RUN conda install -y pytorch==1.10.0 torchvision==0.11.1 torchaudio==0.10.0 cudatoolkit=11.1 -c pytorch -c nvidia

# 기타 의존성 설치
RUN pip install \
    matplotlib numba fire einops scikit-image opencv-python easydict tqdm \
    tensorboard==2.10.1 numpy==1.21.6 scipy msgpack cython cffi

WORKDIR /moon/MonoSDG_3DOD
COPY . /home/knuvi/Desktop/moon/MonoSDG_3DOD

# (선택) DCN/IOU3D 빌드
RUN bash -c '\
if [ -d "visualDet3D/networks/lib/ops/dcn" ]; then \
  cd visualDet3D/networks/lib/ops/dcn && sh make.sh && cd -; \
fi; \
if [ -d "visualDet3D/networks/lib/ops/iou3d" ]; then \
  cd visualDet3D/networks/lib/ops/iou3d && sh make.sh && cd -; \
fi'

# 환경 변수 세팅
ENV PYTHONPATH="/home/knuvi/Desktop/moon/MonoSDG_3DOD"
ENV CUDA_HOME="/usr/local/cuda"
ENV PATH="/usr/local/cuda/bin:${PATH}"
ENV LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

CMD ["/bin/bash"]

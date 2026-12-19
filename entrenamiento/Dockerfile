FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

ARG NNUNET_VERSION=2.8.1

RUN pip install --no-cache-dir "nnunetv2==${NNUNET_VERSION}"

# nnU-Net discovers custom trainers inside its installed package tree.
COPY custom_trainers/nnUNetTrainerEarlyStopping.py /tmp/nnUNetTrainerEarlyStopping.py
RUN python -c "import nnunetv2, pathlib, shutil; target = pathlib.Path(nnunetv2.__file__).parent / 'training' / 'nnUNetTrainer' / 'variants' / 'nnUNetTrainerEarlyStopping.py'; shutil.copy('/tmp/nnUNetTrainerEarlyStopping.py', target)"

ENV nnUNet_raw=/workspace/datasets/nnUNet_raw \
    nnUNet_preprocessed=/workspace/datasets/nnUNet_preprocessed \
    nnUNet_results=/workspace/outputs/nnUNet_results \
    nnUNet_compile=false \
    PYTHONUNBUFFERED=1

WORKDIR /workspace

CMD ["bash"]

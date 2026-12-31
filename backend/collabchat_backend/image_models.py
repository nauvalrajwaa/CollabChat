"""Image models that run on a Colab GPU with stable-diffusion.cpp.

An image model is several files from different repositories, so the working combinations are
listed here. All of them are open to download without accepting a licence first.
"""

from __future__ import annotations

from collabchat_backend.schemas import ImageModel, ImageModelPart

# Marks an image model where a Hugging Face repository id is expected, and its folder on Drive.
REPO_PREFIX = "image:"
FOLDER_PREFIX = "image--"

_QWEN3_4B = ImageModelPart(
    option="--llm",
    repo_id="unsloth/Qwen3-4B-GGUF",
    filename="Qwen3-4B-Q4_K_M.gguf",
    size_bytes=2_497_281_312,
)

IMAGE_MODELS: tuple[ImageModel, ...] = (
    ImageModel(
        id="flux2-klein-4b",
        name="FLUX.2 klein 4B",
        author="Black Forest Labs",
        license="Apache 2.0",
        description="Creates images and edits the ones you attach. Fast, and fits every GPU.",
        can_edit=True,
        steps=4,
        parts=[
            ImageModelPart(
                option="--diffusion-model",
                repo_id="unsloth/FLUX.2-klein-4B-GGUF",
                filename="flux-2-klein-4b-Q8_0.gguf",
                size_bytes=4_300_644_928,
            ),
            _QWEN3_4B,
            ImageModelPart(
                option="--vae",
                repo_id="Comfy-Org/flux2-klein-4B",
                filename="split_files/vae/flux2-vae.safetensors",
                size_bytes=336_211_292,
            ),
        ],
    ),
    ImageModel(
        id="z-image-turbo",
        name="Z-Image Turbo",
        author="Tongyi",
        license="Apache 2.0",
        description="Creates detailed, realistic images and readable text. Cannot edit images.",
        can_edit=False,
        steps=8,
        parts=[
            ImageModelPart(
                option="--diffusion-model",
                repo_id="unsloth/Z-Image-Turbo-GGUF",
                filename="z-image-turbo-Q8_0.gguf",
                size_bytes=7_224_707_136,
            ),
            _QWEN3_4B,
            ImageModelPart(
                option="--vae",
                repo_id="Comfy-Org/z_image_turbo",
                filename="split_files/vae/ae.safetensors",
                size_bytes=335_304_388,
            ),
        ],
    ),
)


def get_image_model(model_id: str) -> ImageModel | None:
    """Look up an image model by its prefixed id, such as `image:flux2-klein-4b`."""
    return next((m for m in IMAGE_MODELS if REPO_PREFIX + m.id == model_id), None)


def build_sd_server_command(
    model: ImageModel, folder: str, *, binary_path: str, host: str, port: int
) -> list[str]:
    """Arguments that serve `model` from `folder`, where its files keep their repository paths."""
    cmd = [binary_path, "--listen-ip", host, "--listen-port", str(port)]
    for part in model.parts:
        cmd += [part.option, f"{folder}/{part.filename}"]
    # These models are distilled: they need few steps and no guidance.
    return [*cmd, "--steps", str(model.steps), "--cfg-scale", "1.0", "--diffusion-fa"]

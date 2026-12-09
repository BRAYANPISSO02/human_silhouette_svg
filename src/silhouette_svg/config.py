"""Centralized configuration and environment-driven settings."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _default_project_root() -> Path:
    """Resolve the repository root relative to this module."""
    return Path(__file__).resolve().parents[2]


def _env_path(var_name: str, default: Path) -> Path:
    value = os.getenv(var_name)
    return Path(value).expanduser().resolve() if value else default


def _resolve_potrace_path(bin_dir: Path) -> Path:
    env_override = os.getenv("SILHOUETTE_POTRACE_PATH")
    if env_override:
        return Path(env_override).expanduser().resolve()
    system_potrace = shutil.which("potrace")
    return Path(system_potrace) if system_potrace else bin_dir / "potrace.exe"


@dataclass(frozen=True)
class Settings:
    """Immutable application settings with optional environment variable overrides."""

    project_root: Path = field(default_factory=_default_project_root)
    device_spec: str = field(default_factory=lambda: os.getenv("SILHOUETTE_DEVICE", "auto"))
    api_host: str = field(default_factory=lambda: os.getenv("SILHOUETTE_API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: int(os.getenv("SILHOUETTE_API_PORT", "8000")))

    @property
    def data_dir(self) -> Path:
        return _env_path("SILHOUETTE_DATA_DIR", self.project_root / "data")

    @property
    def checkpoints_dir(self) -> Path:
        return _env_path("SILHOUETTE_CHECKPOINTS_DIR", self.project_root / "checkpoints")

    @property
    def outputs_dir(self) -> Path:
        return _env_path("SILHOUETTE_OUTPUTS_DIR", self.project_root / "outputs")

    @property
    def bin_dir(self) -> Path:
        return self.project_root / "bin"

    @property
    def frontend_dir(self) -> Path:
        return self.project_root / "frontend"

    # Dataset directories
    @property
    def train_input_dir(self) -> Path:
        return self.data_dir / "input_train"

    @property
    def train_output_dir(self) -> Path:
        return self.data_dir / "output_train"

    @property
    def validation_input_dir(self) -> Path:
        return self.data_dir / "input_val"

    @property
    def validation_output_dir(self) -> Path:
        return self.data_dir / "output_val"

    @property
    def input_seg_dir(self) -> Path:
        return self.data_dir / "input_segmentation"

    @property
    def output_seg_dir(self) -> Path:
        return self.data_dir / "output_segmentation"

    @property
    def state_file(self) -> Path:
        return self.data_dir / "preprocessing_state.json"

    # Model weights & binaries
    @property
    def best_model_path(self) -> Path:
        env_override = os.getenv("SILHOUETTE_BEST_MODEL_PATH")
        if env_override:
            return Path(env_override).expanduser().resolve()
        for candidate in (
            "best_model_informative.pth",
            "best_model_resnet34.pth",
            "best_model.pth",
        ):
            path = self.checkpoints_dir / candidate
            if path.exists():
                return path
        return self.checkpoints_dir / "best_model.pth"

    @property
    def final_model_path(self) -> Path:
        return self.checkpoints_dir / "model_final.pth"

    @property
    def sam_checkpoint(self) -> Path:
        return _env_path(
            "SILHOUETTE_SAM_CHECKPOINT",
            self.project_root / "segment_anything" / "sam_vit_h_4b8939.pth",
        )

    @property
    def potrace_path(self) -> Path:
        return _resolve_potrace_path(self.bin_dir)

    # Pipeline output directories
    @property
    def output_preprocessing_dir(self) -> Path:
        return self.outputs_dir / "preprocessing"

    @property
    def output_unet_dir(self) -> Path:
        return self.outputs_dir / "U_Net"

    @property
    def output_postprocessing_dir(self) -> Path:
        return self.outputs_dir / "postprocessing"

    @property
    def output_vectorization_dir(self) -> Path:
        return self.outputs_dir / "vectorization"

    def ensure_output_dirs(self) -> None:
        """Create all pipeline output directories if they do not exist."""
        for directory in (
            self.output_preprocessing_dir,
            self.output_unet_dir,
            self.output_postprocessing_dir,
            self.output_vectorization_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve a PyTorch device from an explicit override or configured default."""
    import torch

    if isinstance(device, torch.device):
        return device

    spec = (device or settings.device_spec or "auto").lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


settings = Settings()

"""Project configuration: ``.raccord/config.json``, written by ``raccord init``."""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from raccord.core.errors import RaccordError


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DeviceProfileConfig(_Frozen):
    """Single-GPU device stub consumed by the phase scheduler."""

    vram_gb: float = 24.0
    phase_batch_size: int = 4


class BudgetsConfig(_Frozen):
    """Hard escalation-ladder budgets."""

    max_attempts: int = 3
    max_gpu_minutes: float = 10.0


class ProjectConfig(_Frozen):
    """Everything ``raccord render`` needs beyond the world itself."""

    project_id: str
    default_backend: str = "fake"
    device_profile: DeviceProfileConfig = DeviceProfileConfig()
    budgets: BudgetsConfig = BudgetsConfig()


def config_path(project_root: Path) -> Path:
    """Location of the project config file."""
    return Path(project_root) / ".raccord" / "config.json"


def write_config(project_root: Path, config: ProjectConfig) -> None:
    """Persist the project config (init-time; not overwritten by library code)."""
    path = config_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(config.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_config(project_root: Path) -> ProjectConfig:
    """Load the project config.

    Raises:
        RaccordError: If the directory is not an initialized raccord project.
    """
    path = config_path(project_root)
    if not path.exists():
        raise RaccordError(
            f"{project_root} is not a raccord project (no {path.name}); run 'raccord init' first"
        )
    return ProjectConfig.model_validate(json.loads(path.read_text(encoding="utf-8")))

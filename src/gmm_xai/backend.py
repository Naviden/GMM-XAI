"""Robust Python-to-R bridge for the reference mclust backend."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import as_file, files
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import pandas as pd


LOGGER = logging.getLogger(__name__)


class MclustBackendError(RuntimeError):
    """Raised when the R/mclust backend cannot complete a fit."""


@dataclass(frozen=True)
class BackendResult:
    """Serializable results returned by the R backend."""

    samples: pd.DataFrame
    components: pd.DataFrame
    model_selection: pd.DataFrame
    elapsed_seconds: float
    stdout: str
    stderr: str


class MclustBackend:
    """Fit and sample class-conditional GMMs with R's ``mclust`` package.

    R is intentionally kept out-of-process. This preserves the reference
    mclust implementation while avoiding a Python/R ABI dependency through
    rpy2.
    """

    def __init__(self, rscript: str = "Rscript", timeout_seconds: int = 300):
        self.rscript = rscript
        self.timeout_seconds = timeout_seconds

    def check_available(self) -> str:
        """Return backend version information or raise a useful error."""

        executable = shutil.which(self.rscript)
        if executable is None:
            raise MclustBackendError(
                f"Could not find {self.rscript!r}. Install R and ensure Rscript "
                "is available on PATH."
            )

        resource = files("gmm_xai").joinpath("r/mclust_backend.R")
        with as_file(resource) as script:
            completed = self._run([executable, str(script), "--check"])
        return completed.stdout.strip()

    def fit_sample(
        self,
        data: pd.DataFrame,
        *,
        sample_size_per_class: int = 1_000,
        max_components: int = 10,
        fixed_components: int | None = None,
        random_state: int = 42,
    ) -> BackendResult:
        """Fit one mclust model per ``class_id`` and sample each mixture.

        By default, ``mclust`` selects the component count from one through
        ``max_components`` using BIC.  ``fixed_components`` restricts the fit
        to exactly one component count while retaining covariance-model
        selection.  The latter is intended for controlled component-count
        ablations rather than normal explanation runs.
        """

        self._validate_input(
            data,
            sample_size_per_class,
            max_components,
            fixed_components,
        )
        executable = shutil.which(self.rscript)
        if executable is None:
            raise MclustBackendError(
                f"Could not find {self.rscript!r}. Install R and ensure Rscript "
                "is available on PATH."
            )

        resource = files("gmm_xai").joinpath("r/mclust_backend.R")
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="gmm_xai_") as tmp:
            tmp_path = Path(tmp)
            input_path = tmp_path / "input.csv"
            samples_path = tmp_path / "samples.csv"
            components_path = tmp_path / "components.csv"
            models_path = tmp_path / "model_selection.csv"
            data.to_csv(input_path, index=False)

            with as_file(resource) as script:
                completed = self._run(
                    [
                        executable,
                        str(script),
                        str(input_path),
                        str(samples_path),
                        str(components_path),
                        str(models_path),
                        str(sample_size_per_class),
                        str(max_components),
                        str(random_state),
                        "auto" if fixed_components is None else str(fixed_components),
                    ]
                )

            expected = (samples_path, components_path, models_path)
            missing = [str(path) for path in expected if not path.is_file()]
            if missing:
                raise MclustBackendError(
                    "mclust returned successfully but did not create: "
                    + ", ".join(missing)
                )

            samples = pd.read_csv(samples_path)
            components = pd.read_csv(components_path)
            model_selection = pd.read_csv(models_path)

        elapsed = time.perf_counter() - started
        LOGGER.info("mclust backend completed in %.3f seconds", elapsed)
        return BackendResult(
            samples=samples,
            components=components,
            model_selection=model_selection,
            elapsed_seconds=elapsed,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )

    def _run(self, command: list[str]) -> subprocess.CompletedProcess[str]:
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise MclustBackendError(
                f"mclust exceeded the {self.timeout_seconds}-second timeout."
            ) from exc

        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise MclustBackendError(
                f"mclust failed with exit code {completed.returncode}: {detail}"
            )
        return completed

    @staticmethod
    def _validate_input(
        data: pd.DataFrame,
        sample_size_per_class: int,
        max_components: int,
        fixed_components: int | None,
    ) -> None:
        if "class_id" not in data.columns:
            raise ValueError("Backend input must contain a class_id column.")
        if data.columns[-1] != "class_id":
            raise ValueError("class_id must be the final backend input column.")
        if sample_size_per_class < 10:
            raise ValueError("sample_size_per_class must be at least 10.")
        if max_components < 1:
            raise ValueError("max_components must be at least 1.")
        if fixed_components is not None and fixed_components < 1:
            raise ValueError("fixed_components must be at least 1 when supplied.")
        if data.drop(columns="class_id").shape[1] < 1:
            raise ValueError("At least one feature is required.")

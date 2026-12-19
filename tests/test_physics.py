"""Independent physical checks. Run with FD_DEVICE=torch-cpu or cuda for Torch."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from gpu_fd_parquet import get_backend

import validate_stage0
import validate_stage1

DEVICE = os.environ.get("FD_DEVICE", "numpy")
HERE = Path(__file__).parent


@pytest.mark.parametrize(
    "gate",
    [
        func
        for module in (validate_stage0, validate_stage1)
        for name, func in vars(module).items()
        if name.startswith("gate_")
    ],
    ids=lambda gate: gate.__name__,
)
def test_reference(gate):
    result = gate(get_backend(DEVICE))
    assert result["passed"], result


@pytest.mark.parametrize("suite", ["crossings", "pairing", "compact", "coupled"])
def test_independent_sums(suite):
    subprocess.run(
        [sys.executable, str(HERE / f"validate_{suite}.py"), "--device", DEVICE],
        check=True,
    )


@pytest.mark.skipif(
    not Path("Wu_point_U5.6.h5").exists(), reason="Optional Wu dataset not downloaded"
)
def test_ctint_reference():
    subprocess.run([sys.executable, str(HERE / "validate_lihm.py")], check=True)

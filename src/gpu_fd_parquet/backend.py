"""Dual FP64 (complex128 / float64) tensor backend: PyTorch (CUDA/CPU) with pure NumPy fallback.

Enforces strict FP64 precision everywhere because complex64 fails C4 symmetry and
strong-coupling condition-number gates in DGA/parquet solvers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import torch  # type: ignore

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    HAS_TORCH = False


@dataclass(frozen=True)
class Backend:
    name: str  # "torch" or "numpy"
    device: str  # "cuda", "cpu"
    xp: Any  # torch or numpy module

    @property
    def is_torch(self) -> bool:
        return self.name == "torch"

    @property
    def is_cuda(self) -> bool:
        return self.is_torch and self.device.startswith("cuda")

    @property
    def complex_dtype(self) -> Any:
        return torch.complex128 if self.is_torch else np.complex128

    @property
    def real_dtype(self) -> Any:
        return torch.float64 if self.is_torch else np.float64

    def asarray(self, arr: Any, complex_type: bool = True) -> Any:
        dtype = self.complex_dtype if complex_type else self.real_dtype
        if self.is_torch:
            if isinstance(arr, torch.Tensor):
                return arr.to(device=self.device, dtype=dtype)
            return torch.as_tensor(np.asarray(arr), device=self.device, dtype=dtype)
        return np.asarray(arr, dtype=dtype)

    def zeros(self, shape: tuple[int, ...], complex_type: bool = True) -> Any:
        dtype = self.complex_dtype if complex_type else self.real_dtype
        if self.is_torch:
            return torch.zeros(shape, device=self.device, dtype=dtype)
        return np.zeros(shape, dtype=dtype)

    def ones(self, shape: tuple[int, ...], complex_type: bool = True) -> Any:
        dtype = self.complex_dtype if complex_type else self.real_dtype
        if self.is_torch:
            return torch.ones(shape, device=self.device, dtype=dtype)
        return np.ones(shape, dtype=dtype)

    def eye(self, n: int, complex_type: bool = True) -> Any:
        dtype = self.complex_dtype if complex_type else self.real_dtype
        if self.is_torch:
            return torch.eye(n, device=self.device, dtype=dtype)
        return np.eye(n, dtype=dtype)

    def clone(self, arr: Any) -> Any:
        return arr.clone() if self.is_torch else arr.copy()

    def to_numpy(self, arr: Any) -> np.ndarray:
        if self.is_torch and isinstance(arr, torch.Tensor):
            return arr.detach().cpu().numpy()
        return np.asarray(arr)

    def matmul(self, a: Any, b: Any) -> Any:
        return torch.matmul(a, b) if self.is_torch else np.matmul(a, b)

    def einsum(self, expr: str, *operands: Any) -> Any:
        if self.is_torch:
            return torch.einsum(expr, *operands)
        return np.einsum(expr, *operands, optimize=True)

    def solve(self, a: Any, b: Any) -> Any:
        if self.is_torch:
            return torch.linalg.solve(a, b)
        return np.linalg.solve(a, b)

    def fft2(self, a: Any, axes: tuple[int, int] = (0, 1)) -> Any:
        if self.is_torch:
            return torch.fft.fft2(a, dim=axes)
        return np.fft.fft2(a, axes=axes)

    def ifft2(self, a: Any, axes: tuple[int, int] = (0, 1)) -> Any:
        if self.is_torch:
            return torch.fft.ifft2(a, dim=axes)
        return np.fft.ifft2(a, axes=axes)

    def roll(self, a: Any, shifts: tuple[int, ...], dims: tuple[int, ...]) -> Any:
        if self.is_torch:
            return torch.roll(a, shifts=shifts, dims=dims)
        return np.roll(a, shift=shifts, axis=dims)

    def flip(self, a: Any, dims: tuple[int, ...]) -> Any:
        if self.is_torch:
            return torch.flip(a, dims=dims)
        return np.flip(a, axis=dims)

    def conj(self, a: Any) -> Any:
        return torch.conj(a) if self.is_torch else np.conj(a)

    def real(self, a: Any) -> Any:
        return torch.real(a) if self.is_torch else np.real(a)

    def imag(self, a: Any) -> Any:
        return torch.imag(a) if self.is_torch else np.imag(a)

    def norm(self, a: Any) -> float:
        if self.is_torch:
            return float(torch.linalg.vector_norm(a).item())
        return float(np.linalg.norm(a))

    def max_abs(self, a: Any) -> float:
        if self.is_torch:
            return float(torch.max(torch.abs(a)).item())
        return float(np.max(np.abs(a)))

    def vdot(self, a: Any, b: Any) -> complex:
        if self.is_torch:
            return complex(torch.vdot(a.reshape(-1), b.reshape(-1)).item())
        return complex(np.vdot(a.reshape(-1), b.reshape(-1)))

    def concat(self, seq: list[Any], axis: int = 0) -> Any:
        if self.is_torch:
            return torch.cat(seq, dim=axis)
        return np.concatenate(seq, axis=axis)

    def stack(self, seq: list[Any], axis: int = 0) -> Any:
        if self.is_torch:
            return torch.stack(seq, dim=axis)
        return np.stack(seq, axis=axis)

    def synchronize(self) -> None:
        if self.is_cuda:
            torch.cuda.synchronize()


def get_backend(device: str = "auto") -> Backend:
    """Select backend: 'auto' prefers torch CUDA -> numpy/torch CPU."""
    if device == "numpy":
        return Backend(name="numpy", device="cpu", xp=np)
    if device == "cuda":
        if not HAS_TORCH or not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but PyTorch with CUDA is not available.")
        return Backend(name="torch", device="cuda", xp=torch)
    if device == "torch-cpu":
        if not HAS_TORCH:
            raise RuntimeError("torch-cpu requested but PyTorch is not installed.")
        return Backend(name="torch", device="cpu", xp=torch)
    if device == "auto":
        if HAS_TORCH and torch.cuda.is_available():
            return Backend(name="torch", device="cuda", xp=torch)
        if HAS_TORCH:
            return Backend(name="torch", device="cpu", xp=torch)
        return Backend(name="numpy", device="cpu", xp=np)
    raise ValueError(
        f"Unknown device '{device}'. Use 'auto', 'cuda', 'torch-cpu', or 'numpy'."
    )

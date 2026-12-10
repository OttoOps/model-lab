import os

import numpy as np
from numpy.typing import NDArray

def gguf_index(
    path: str | os.PathLike[str],
) -> tuple[int, list[tuple[str, int, list[int], int]]]: ...
def dequantize(raw: NDArray[np.uint8], qtype: int) -> NDArray[np.float32]: ...
def requantize(
    raw: NDArray[np.uint8],
    qtype: int,
    values: NDArray[np.float32] | NDArray[np.float64],
) -> NDArray[np.uint8]: ...
def roundtrip(
    raw: NDArray[np.uint8], qtype: int, reencode: bool
) -> tuple[NDArray[np.uint8], int]: ...
def roundtrip_span(
    fd: int, offset: int, n_bytes: int, qtype: int, reencode: bool
) -> int: ...

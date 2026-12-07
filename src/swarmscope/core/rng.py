"""Explicit independent RNG streams with pickle-free JSON state serialization."""

from __future__ import annotations

import json
from typing import Any

import numpy as np


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


class SwarmRNG:
    """Container managing 3 independent PCG64 Generator streams."""

    def __init__(
        self,
        master_seed: int,
        *,
        init_rng: np.random.Generator | None = None,
        noise_rng: np.random.Generator | None = None,
        extension_rng: np.random.Generator | None = None,
    ) -> None:
        if isinstance(master_seed, bool) or not isinstance(master_seed, int) or master_seed < 0:
            raise ValueError(f"master_seed must be a non-negative integer, got {master_seed!r}")
        self.master_seed = int(master_seed)
        if init_rng is None or noise_rng is None or extension_rng is None:
            ss = np.random.SeedSequence(self.master_seed)
            children = ss.spawn(3)
            self.init_rng = np.random.Generator(np.random.PCG64(children[0]))
            self.noise_rng = np.random.Generator(np.random.PCG64(children[1]))
            self.extension_rng = np.random.Generator(np.random.PCG64(children[2]))
        else:
            self.init_rng = init_rng
            self.noise_rng = noise_rng
            self.extension_rng = extension_rng

    @classmethod
    def from_seed(cls, master_seed: int) -> SwarmRNG:
        return cls(master_seed=master_seed)

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize all 3 PCG64 stream states into a strictly JSON-safe dictionary."""
        return {
            "master_seed": self.master_seed,
            "bit_generator": "PCG64",
            "streams": {
                "init_rng": _to_json_safe(self.init_rng.bit_generator.state),
                "noise_rng": _to_json_safe(self.noise_rng.bit_generator.state),
                "extension_rng": _to_json_safe(self.extension_rng.bit_generator.state),
            },
        }

    def to_json_str(self) -> str:
        """Serialize RNG state to a UTF-8 JSON string (no pickle)."""
        return json.dumps(self.to_json_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> SwarmRNG:
        """Restore exact PCG64 generator states from a JSON-compatible dictionary."""
        master_seed = int(data["master_seed"])
        streams = data["streams"]

        def _restore_stream(state_dict: dict[str, Any]) -> np.random.Generator:
            bg = np.random.PCG64()
            bg.state = {
                "bit_generator": str(state_dict["bit_generator"]),
                "state": {
                    "state": int(state_dict["state"]["state"]),
                    "inc": int(state_dict["state"]["inc"]),
                },
                "has_uint32": int(state_dict["has_uint32"]),
                "uinteger": int(state_dict["uinteger"]),
            }
            return np.random.Generator(bg)

        return cls(
            master_seed=master_seed,
            init_rng=_restore_stream(streams["init_rng"]),
            noise_rng=_restore_stream(streams["noise_rng"]),
            extension_rng=_restore_stream(streams["extension_rng"]),
        )

    @classmethod
    def from_json_str(cls, payload: str) -> SwarmRNG:
        """Restore exact PCG64 generator states from a JSON string."""
        return cls.from_json_dict(json.loads(payload))

    def clone(self) -> SwarmRNG:
        """Return an independent deep copy at the exact current RNG states."""
        return self.from_json_dict(self.to_json_dict())

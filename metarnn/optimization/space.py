"""Bounded, typed and conditional configuration search."""

import numpy as np


class SearchSpace:
    """Map a unit hypercube onto typed configurations in declaration order."""

    def __init__(self, space: dict):
        self.fields = {}
        for name, value in space.items():
            spec = (
                dict(value)
                if isinstance(value, dict)
                else {"type": "categorical", "choices": value}
            )
            kind = spec.get("type")
            if kind == "binary":
                spec["choices"] = [False, True]
            elif kind == "categorical":
                if not isinstance(spec.get("choices"), (tuple, list)) or not spec["choices"]:
                    raise ValueError(f"Empty or invalid choices for {name}")
            elif kind in ("integer", "float"):
                lo, hi = spec["low"], spec["high"]
                if lo > hi or not np.isfinite([lo, hi]).all() or (spec.get("log") and lo <= 0):
                    raise ValueError(f"Invalid bounds for {name}")
                if kind == "integer" and (int(lo) != lo or int(hi) != hi):
                    raise ValueError("Integer ranges require integer endpoints")
            else:
                raise ValueError(f"Invalid field type for {name}")
            if not set(spec.get("when", {})) <= self.fields.keys():
                raise ValueError("Conditional fields must follow their dependencies")
            self.fields[name] = spec

    def decode(self, v) -> dict:
        """Use equal-width bins, including the upper endpoint."""
        if np.shape(v) != (len(self.fields),) or not np.all(
            (np.array(v) >= 0) & (np.array(v) <= 1)
        ):
            raise ValueError("Expected a unit-cube vector matching the space")
        result = {}
        for (name, spec), x in zip(self.fields.items(), v, strict=True):
            if not all(k in result and result[k] == val for k, val in spec.get("when", {}).items()):
                continue
            if "choices" in spec:
                items = spec["choices"]
                value = items[min(int(x * len(items)), len(items) - 1)]
            else:
                lo, hi = spec["low"], spec["high"]
                integer = spec["type"] == "integer"
                if spec.get("log"):
                    value = float(np.exp(np.log(lo) + x * np.log(hi / lo)))
                    if integer:
                        value = int(round(value))
                else:
                    value = (
                        int(min(int(x * (hi - lo + 1)) + lo, hi))
                        if integer
                        else float(lo + x * (hi - lo))
                    )
            result[name] = value
        return result

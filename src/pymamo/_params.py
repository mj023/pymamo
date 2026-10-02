"""Nested parameters, resolved as in pylcm.

A parameter used by an agent block is looked up under the block's name, then at
the top level, so a top-level value applies to every block that needs it.
Parameters of the model's own functions are top-level only. A value at both
levels is an error, as is a key that no function uses.

"""

import copy
import dataclasses
from collections.abc import Mapping
from typing import Any

Params = Mapping[str, Any]

Template = dict[str, dict[str, None] | None]
"""Parameter name -> None for a scalar, or a dict of its entries."""


@dataclasses.dataclass(frozen=True)
class ParamSpec:
    model: Template
    """Parameters of the model's functions, laws of motion and conditions."""

    blocks: dict[str, Template]
    """Parameters each agent block needs."""

    def template(self) -> dict[str, Any]:
        """Every parameter at its most specific level, with None placeholders.

        Block parameters that the model's functions also use appear only at the
        top level, where both find them.
        """
        template: dict[str, Any] = copy.deepcopy(self.model)
        for block, names in self.blocks.items():
            own = {n: copy.deepcopy(t) for n, t in names.items() if n not in self.model}
            if own:
                template[block] = own
        return template

    def resolve(self, params: Params) -> tuple[dict[str, Any], dict[str, dict]]:
        """Split `params` into the model's and each block's parameters."""
        errors = _Errors()
        model = {
            name: _lookup(params, name, nested, path=name, errors=errors)
            for name, nested in self.model.items()
        }
        blocks = {}
        for block, names in self.blocks.items():
            own = params.get(block, {})
            if not isinstance(own, Mapping):
                errors.invalid.append(f"{block} (expected a dict of parameters)")
                own = {}
            blocks[block] = {
                name: self._resolve_block_param(
                    params, block, own, name, nested, errors
                )
                for name, nested in names.items()
            }
            errors.unknown += [f"{block}.{k}" for k in own if k not in names]
        used = set(self.model) | set(self.blocks)
        used |= {name for names in self.blocks.values() for name in names}
        errors.unknown += [k for k in params if k not in used]
        errors.raise_if_any()
        return model, blocks

    def _resolve_block_param(
        self,
        params: Params,
        block: str,
        own: Mapping,
        name: str,
        nested: dict | None,
        errors: _Errors,
    ) -> Any:  # noqa: ANN401
        if name in own and name in params:
            errors.ambiguous.append(f"{name} (top level and {block}.{name})")
            return None
        if name in own:
            return _lookup(own, name, nested, path=f"{block}.{name}", errors=errors)
        if name in params:
            # Missing top-level entries are reported for the model already.
            return _lookup(params, name, nested, path=name, errors=errors)
        if name not in self.model:
            errors.missing.append(f"{block}.{name}")
        return None


@dataclasses.dataclass
class _Errors:
    missing: list[str] = dataclasses.field(default_factory=list)
    ambiguous: list[str] = dataclasses.field(default_factory=list)
    unknown: list[str] = dataclasses.field(default_factory=list)
    invalid: list[str] = dataclasses.field(default_factory=list)

    def raise_if_any(self) -> None:
        messages = []
        if self.missing:
            messages.append(f"Missing parameters: {sorted(set(self.missing))}.")
        if self.ambiguous:
            messages.append(
                f"Parameters set at more than one level: {sorted(self.ambiguous)}."
            )
        if self.unknown:
            messages.append(f"Unknown parameters: {sorted(self.unknown)}.")
        if self.invalid:
            messages.append(f"Invalid parameters: {sorted(self.invalid)}.")
        if messages:
            raise ValueError(" ".join(messages))


def _lookup(
    params: Mapping, name: str, nested: dict | None, *, path: str, errors: _Errors
) -> Any:  # noqa: ANN401
    if name not in params:
        errors.missing.append(path)
        return None
    value = params[name]
    if nested is None:
        return value
    if not isinstance(value, Mapping):
        errors.invalid.append(f"{path} (expected a dict with keys {sorted(nested)})")
        return None
    errors.missing += [f"{path}.{k}" for k in nested if k not in value]
    errors.unknown += [f"{path}.{k}" for k in value if k not in nested]
    return value

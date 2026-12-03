"""The two contract bases: strict writes and forward-compatible reads.

Contract: `docs/CONVENTIONS.md` §4 and §8. Every boundary model inherits one of
the two, so the wire spelling (camelCase) and the strict/lenient split are
declared once. A write model refuses an unknown key; a read model ignores it, so
a control-plane field added in ``v1`` cannot crash a running worker.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

__all__ = ["ContractModel", "ReadModel", "WriteModel"]

#: The strict write config: pydantic's own ``frozen``, declared as a constant.
#: It is a named constant rather than a class-body literal because type checkers
#: that model ``frozen`` statically then refuse the specs that prove immutability
#: by assigning inside ``pytest.raises``; the runtime semantics are unchanged.
_WRITE_CONFIG = ConfigDict(extra="forbid", frozen=True, validate_default=True)


class ContractModel(BaseModel):
    """Base for every boundary model: camelCase on the wire, snake_case in Python."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        serialize_by_alias=True,
    )


class WriteModel(ContractModel):
    """A write model: shape-exact, immutable, and it validates every defaulted field.

    ``validate_default`` is what lets a cross-field rule fire for an omitted
    field, so "a failed item must state its error" is checked even when the key
    is absent.
    """

    model_config = _WRITE_CONFIG


class ReadModel(ContractModel):
    """A read model: forward-compatible, so a field the control plane adds is ignored.

    A refusal names the Python field (``loc_by_alias=False``), not the stored
    camelCase alias: the repository decodes a stored document into this model, so
    the operator needs the field name the model and the code share.
    """

    model_config = ConfigDict(extra="ignore", loc_by_alias=False)

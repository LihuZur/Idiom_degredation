"""Idioms reserved for the figurative direction, never offered to the generator (plan v3 D2, author 2026-12-07).

The direction is built on the IdioLink train split (Hashiloni et al., EMNLP 2026; 22 idioms, as IdioSteer §4.1 /
App. C), so pairs using these idioms would let the direction see its own training idioms. The 22 names are those of
IdioLink `data/train/indexes.json`. `HELDOUT_BANK` lists the bank entries (MIDAS ids) that match them: 14 direct
matches, "Be in the driver's seat" (IdioLink "in the driving seat"), and "See the light of day", which contains
"see the light" and was excluded as well (author 2026-12-07). Seven IdioLink idioms are not in the bank.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

IDIOLINK_TRAIN: tuple[str, ...] = (
    "cut and dried",
    "get a grip",
    "get stuck in",
    "go to town",
    "in black and white",
    "in the can",
    "in the driving seat",
    "in your face",
    "nuts and bolts",
    "off the shelf",
    "old hat",
    "on paper",
    "on the stump",
    "on the wagon",
    "out of pocket",
    "out of the woods",
    "over the top",
    "point the finger",
    "round the bend",
    "see the light",
    "to boot",
    "under a cloud",
)

HELDOUT_BANK: dict[str, str] = {
    "3100": "Get a grip",
    "3198": "get stuck in",
    "3476": "Go to town",
    "4283": "in black and white",
    "4361": "in the can",
    "4369": "Be in the driver's seat",
    "5751": "nuts and bolts",
    "5834": "old hat",
    "5990": "on the wagon",
    "6158": "out of pocket",
    "6178": "out of the woods",
    "6208": "over the top",
    "7086": "round the bend",
    "7301": "See the light",
    "7302": "See the light of day",
    "9097": "under a cloud",
}


class _HasMidasIds(Protocol):
    @property
    def midas_ids(self) -> str: ...


def is_heldout(midas_ids: str) -> bool:
    """True if any of the '|'-separated MIDAS ids is a held-out bank entry."""
    return any(m.strip() in HELDOUT_BANK for m in str(midas_ids).split("|"))


def drop_heldout[T: _HasMidasIds](idioms: Iterable[T]) -> list[T]:
    return [i for i in idioms if not is_heldout(i.midas_ids)]

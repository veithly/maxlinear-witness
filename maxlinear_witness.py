"""Exact witnesses for nonnegative max-linear objectives."""
from dataclasses import dataclass
from typing import Iterable, Tuple

__all__ = ["MaxLinearModel", "ColumnPruning", "Evaluation"]


def _items(value, name):
    if isinstance(value, (str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} must be a non-text iterable")
    try:
        return tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an iterable") from exc


def _integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative int (not bool)")
    return value


def _vector(value, name, length=None):
    items = _items(value, name)
    if length is not None and len(items) != length:
        raise ValueError(f"{name} must have length {length}; got {len(items)}")
    return tuple(_integer(item, f"{name}[{i}]")
                 for i, item in enumerate(items))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


@dataclass(frozen=True)
class Evaluation:
    """Exact objective breakdown; sign is -1, 0, or 1."""
    mass_term: int
    family_maxima: Tuple[int, ...]
    weighted_penalty: int
    score: int

    @property
    def sign(self) -> int:
        return (self.score > 0) - (self.score < 0)

    @property
    def strictly_positive(self) -> bool:
        return self.score > 0


@dataclass(frozen=True, init=False)
class MaxLinearModel:
    """Mass dot product less a sum of penalized row-family maxima.

    All coefficients are nonnegative built-in integers. Empty row families
    have maximum zero. The mass vector determines the number of columns.
    """
    mass: Tuple[int, ...]
    families: Tuple[Tuple[Tuple[int, ...], ...], ...]
    penalties: Tuple[int, ...]

    def __init__(self, mass: Iterable[int],
                 row_families: Iterable[Iterable[Iterable[int]]],
                 penalties: Iterable[int]):
        mass = _vector(mass, "mass")
        outer = _items(row_families, "row_families")
        pens = _vector(penalties, "penalties", len(outer))
        families = tuple(
            tuple(_vector(row, f"row_families[{f}][{r}]", len(mass))
                  for r, row in enumerate(_items(family, f"row_families[{f}]")))
            for f, family in enumerate(outer))
        object.__setattr__(self, "mass", mass)
        object.__setattr__(self, "families", families)
        object.__setattr__(self, "penalties", pens)

    @property
    def dimension(self) -> int:
        return len(self.mass)

    @property
    def active_columns(self) -> Tuple[int, ...]:
        """Sorted columns present in mass or a positive-penalty family."""
        active = [v > 0 for v in self.mass]
        for family, penalty in zip(self.families, self.penalties):
            if penalty > 0:
                for row in family:
                    for i, coefficient in enumerate(row):
                        if coefficient > 0:
                            active[i] = True
        return tuple(i for i, flag in enumerate(active) if flag)

    def evaluate(self, weights: Iterable[int]) -> Evaluation:
        w = _vector(weights, "weights", self.dimension)
        mass = _dot(self.mass, w)
        maxima = tuple(max((_dot(r, w) for r in bank), default=0)
                       for bank in self.families)
        loss = _dot(maxima, self.penalties)
        return Evaluation(mass, maxima, loss, mass - loss)

    def score(self, weights: Iterable[int]) -> int:
        return self.evaluate(weights).score

    def is_strictly_positive(self, weights: Iterable[int]) -> bool:
        return self.evaluate(weights).strictly_positive

    def prune_columns(self) -> "ColumnPruning":
        """Delete exactly the inactive columns, retaining family metadata."""
        cols = self.active_columns

        def restrict(row):
            return tuple(row[i] for i in cols)

        reduced = MaxLinearModel(
            restrict(self.mass),
            (map(restrict, bank) for bank in self.families),
            self.penalties)
        return ColumnPruning(reduced, self.dimension, cols)


@dataclass(frozen=True)
class ColumnPruning:
    """Reduced model and validated map between weight-vector coordinates."""
    model: MaxLinearModel
    original_dimension: int
    columns: Tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.model, MaxLinearModel):
            raise ValueError("model must be a MaxLinearModel")
        n = _integer(self.original_dimension, "original_dimension")
        cols = _vector(self.columns, "columns", self.model.dimension)
        if any(i >= n for i in cols) or any(a >= b for a, b in zip(cols, cols[1:])):
            raise ValueError("columns must be strictly increasing and in range")
        object.__setattr__(self, "columns", cols)

    @property
    def omitted_columns(self) -> Tuple[int, ...]:
        kept = set(self.columns)
        return tuple(i for i in range(self.original_dimension) if i not in kept)

    def compress(self, weights: Iterable[int]) -> Tuple[int, ...]:
        w = _vector(weights, "weights", self.original_dimension)
        return tuple(w[i] for i in self.columns)

    def expand(self, weights: Iterable[int], *, fill: int = 0) -> Tuple[int, ...]:
        w = _vector(weights, "weights", self.model.dimension)
        full = [_integer(fill, "fill")] * self.original_dimension
        for i, coefficient in zip(self.columns, w):
            full[i] = coefficient
        return tuple(full)

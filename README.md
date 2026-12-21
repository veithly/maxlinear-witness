# Max-linear Witness

An exact, dependency-free checker for nonnegative max-linear witness vectors. Given a mass vector `m`, row families `R_f`, nonnegative penalties `c_f`, and a weight vector `w`, it evaluates

```text
score(w) = dot(m, w) - sum_f c_f * max({dot(row, w): row in R_f} union {0})
```

All inputs are built-in nonnegative integers, excluding booleans. The mass vector defines the width, every row and weight vector must match that width, and there must be one penalty per family. Empty row families contribute zero. Empty dimensions and empty sets of families are supported. Inputs may be one-shot iterables. Invalid values and shapes raise `ValueError`.

```python
from maxlinear_witness import MaxLinearModel

model = MaxLinearModel(
    mass=(3, 0, 0, 0),
    row_families=(((0, 2, 0, 0),), ((1, 0, 5, 7),)),
    penalties=(4, 0),
)
weights = (3, 1, 2, 8)
result = model.evaluate(weights)
assert result.score == 1 and result.sign == 1
assert result.strictly_positive

pruning = model.prune_columns()
assert pruning.columns == (0, 1)
reduced = pruning.compress(weights)
assert reduced == (3, 1)
assert pruning.model.score(reduced) == result.score
assert pruning.expand(reduced) == (3, 1, 0, 0)
```

## Why pruning is exact

A column is **active** if its mass coefficient is positive or it has a positive coefficient in a row with positive family penalty. Otherwise its mass coefficient is zero and it does not contribute to any row that can affect the score. In particular, deleting an inactive column does not alter the mass term or any positively penalized maximum. Keeping or changing the weights of deleted columns has no effect on the score.

For each full vector, compression preserves its score. For each compressed vector, expansion by zeros (or any nonnegative integer `fill`) preserves its score and compresses back to that vector. Expanding a compressed full vector is a canonical representative, not an inverse on the omitted values. A zero-penalty family's **reported raw maximum** may change; its contribution to the objective remains zero.

The objective is positively homogeneous: multiplying a vector by a positive scalar multiplies its score by the same scalar. Projecting and lifting therefore preserve the existence of a strictly positive ray in the nonnegative orthant. If the projected vector is zero, so is the full score, so no positive ray is lost this way. These statements concern the objective and nonnegative orthant only, not arbitrary additional coordinate constraints. “Active” is a structural rule, not a claim that further cancellations are impossible.

No floating-point arithmetic, solver, or third-party library is used. Python 3.9+ syntax. MIT licensed.

```sh
python -m unittest -v
```

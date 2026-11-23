"""Deterministic random numbers.

Two building blocks:

* :class:`Stream` — a sequential stream for one process purpose on one day (and partition),
  seeded with ``SeedSequence(seed, spawn_key=(WORLD_VERSION, *keys, blake2b(name)))`` and
  backed by Philox. Each process purpose has its own stream, so adding a new process never
  shifts the numbers another process sees.
* :func:`keyed_u64` — a vectorized keyed hash (splitmix64) for random access to entity
  attributes: ``keyed_u64(seed, "customer.name", customer_ids)`` always gives the same value
  for the same customer, independent of order or batch.

All samplers are implemented here on top of the raw 64-bit output of the bit generator instead
of numpy's ``Generator`` methods, whose algorithms may change between numpy versions. Python's
``hash()`` is never used and nothing depends on dict or set iteration order.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from brick_and_batch._version import WORLD_VERSION

_U64 = np.uint64
_GOLDEN = _U64(0x9E3779B97F4A7C15)
_C1 = _U64(0xBF58476D1CE4E5B9)
_C2 = _U64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = _U64(30), _U64(27), _U64(31), _U64(11)
_INV53 = 1.0 / 9007199254740992.0  # 2**-53
_TWO53 = 9007199254740992.0


def name_key(name: str) -> int:
    """Stable 64-bit key of a stream or attribute name (blake2b)."""
    return int.from_bytes(hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest(), "little")


def _mix(z: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer on a uint64 array (wrapping arithmetic)."""
    with np.errstate(over="ignore"):
        z = (z ^ (z >> _S30)) * _C1
        z = (z ^ (z >> _S27)) * _C2
        return z ^ (z >> _S31)


def _as_u64(value: Any) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype == np.uint64:
        return arr
    if arr.dtype.kind in "iub":
        return arr.astype(np.int64).view(np.uint64)
    raise TypeError(f"keys must be integers, got {arr.dtype}")


def keyed_u64(seed: int, name: str, *keys: Any) -> np.ndarray:
    """Vectorized keyed hash: uint64 array broadcast over the key arrays."""
    base = (int(seed) * 0x9E3779B97F4A7C15 ^ name_key(name) ^ (WORLD_VERSION << 48)) & 0xFFFFFFFFFFFFFFFF
    h = _mix(np.asarray([base], dtype=np.uint64))
    with np.errstate(over="ignore"):
        for i, key in enumerate(keys):
            k = _as_u64(key)
            h = _mix(h ^ (k + _GOLDEN * _U64(i + 1)))
    return h


def keyed_unit(seed: int, name: str, *keys: Any) -> np.ndarray:
    """Keyed uniform float in [0, 1) (53-bit)."""
    return (keyed_u64(seed, name, *keys) >> _S11).astype(np.float64) * _INV53


def keyed_int(seed: int, name: str, low: Any, high: Any, *keys: Any) -> np.ndarray:
    """Keyed integer in [low, high)."""
    u = keyed_unit(seed, name, *keys)
    low_a = np.asarray(low, dtype=np.int64)
    span = np.asarray(high, dtype=np.int64) - low_a
    return low_a + np.minimum((u * span).astype(np.int64), np.maximum(span - 1, 0))


def keyed_choice(seed: int, name: str, n_options: int, *keys: Any) -> np.ndarray:
    return keyed_int(seed, name, 0, n_options, *keys)


def keyed_weighted(seed: int, name: str, weights: Sequence[float] | np.ndarray, *keys: Any) -> np.ndarray:
    cum = np.cumsum(np.asarray(weights, dtype=np.float64))
    u = keyed_unit(seed, name, *keys) * cum[-1]
    return np.minimum(np.searchsorted(cum, u, side="right"), len(cum) - 1)


class Stream:
    """Sequential random stream for one purpose (and day/partition)."""

    __slots__ = ("_bg", "name")

    def __init__(self, seed: int, name: str, *keys: int) -> None:
        spawn_key = (WORLD_VERSION, *(int(k) & 0xFFFFFFFFFFFFFFFF for k in keys), name_key(name))
        self._bg = np.random.Philox(np.random.SeedSequence(int(seed), spawn_key=spawn_key))
        self.name = name

    # -- raw ---------------------------------------------------------------------------------
    def raw(self, n: int) -> np.ndarray:
        if n <= 0:
            return np.empty(0, dtype=np.uint64)
        return np.asarray(self._bg.random_raw(int(n)), dtype=np.uint64)

    # -- continuous ----------------------------------------------------------------------------
    def uniform(self, n: int, low: Any = 0.0, high: Any = 1.0) -> np.ndarray:
        """Uniform floats in [low, high) with 53-bit resolution."""
        u = (self.raw(n) >> _S11).astype(np.float64) * _INV53
        return np.asarray(low, dtype=np.float64) + u * (
            np.asarray(high, dtype=np.float64) - np.asarray(low, dtype=np.float64)
        )

    def _open_unit(self, n: int) -> np.ndarray:
        """Uniform floats in (0, 1]."""
        return ((self.raw(n) >> _S11).astype(np.float64) + 1.0) * _INV53

    def normal(self, n: int, mean: Any = 0.0, sd: Any = 1.0) -> np.ndarray:
        """Box–Muller (cosine branch); consumes 2n raw values."""
        u1 = self._open_unit(n)
        u2 = self.uniform(n)
        z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)
        return np.asarray(mean, dtype=np.float64) + np.asarray(sd, dtype=np.float64) * z

    def lognormal(self, n: int, mu: Any = 0.0, sigma: Any = 1.0) -> np.ndarray:
        return np.exp(self.normal(n, mu, sigma))

    def exponential(self, n: int, scale: Any = 1.0) -> np.ndarray:
        return -np.log1p(-self.uniform(n)) * np.asarray(scale, dtype=np.float64)

    # -- discrete ------------------------------------------------------------------------------
    def integers(self, low: Any, high: Any, n: int) -> np.ndarray:
        """Integers in [low, high) (int64). ``low``/``high`` may be arrays of length n."""
        u = self.uniform(n)
        low_a = np.asarray(low, dtype=np.int64)
        span = np.asarray(high, dtype=np.int64) - low_a
        return low_a + np.minimum((u * span).astype(np.int64), np.maximum(span - 1, 0))

    def bernoulli(self, p: Any, n: int) -> np.ndarray:
        """Boolean array; integer threshold on the top 53 bits."""
        threshold = np.floor(np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0) * _TWO53).astype(np.uint64)
        return (self.raw(n) >> _S11) < threshold

    def choice(self, weights: Sequence[float] | np.ndarray, n: int) -> np.ndarray:
        """Weighted choice of indices (with replacement)."""
        cum = np.cumsum(np.asarray(weights, dtype=np.float64))
        u = self.uniform(n) * cum[-1]
        return np.minimum(np.searchsorted(cum, u, side="right"), len(cum) - 1)

    def choice_cum(self, cum: np.ndarray, n: int) -> np.ndarray:
        """Weighted choice from a precomputed cumulative weight array."""
        u = self.uniform(n) * cum[-1]
        return np.minimum(np.searchsorted(cum, u, side="right"), len(cum) - 1)

    def poisson(self, lam: Any, n: int | None = None) -> np.ndarray:
        """Poisson counts: inversion below 30, normal approximation above.

        Always consumes 3n raw values, whatever the rates, so stream consumption is stable.
        """
        lam_a = np.asarray(lam, dtype=np.float64)
        if n is None:
            n = int(lam_a.size)
        lam_a = np.broadcast_to(lam_a, (n,)).astype(np.float64)
        u = self.uniform(n)
        z = self.normal(n)
        out = np.zeros(n, dtype=np.int64)

        small = lam_a < 30.0
        idx = np.nonzero(small)[0]
        if idx.size:
            lv, uu = lam_a[idx], u[idx]
            p = np.exp(-lv)
            s = p.copy()
            k = np.zeros(idx.size, dtype=np.int64)
            active = uu > s
            for _ in range(200):
                if not active.any():
                    break
                k[active] += 1
                p[active] *= lv[active] / k[active]
                s[active] += p[active]
                active &= uu > s
            out[idx] = k
        big = ~small
        if big.any():
            lb = lam_a[big]
            out[big] = np.maximum(0, np.floor(lb + np.sqrt(lb) * z[big] + 0.5)).astype(np.int64)
        return out

    def geometric(self, p: Any, n: int) -> np.ndarray:
        """Number of trials until the first success (>= 1)."""
        u = self.uniform(n)
        p_a = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
        with np.errstate(divide="ignore"):
            k = np.floor(np.log1p(-u) / np.log1p(-p_a)) + 1.0
        k = np.where(p_a >= 1.0, 1.0, k)
        return k.astype(np.int64)

    def permutation(self, n: int) -> np.ndarray:
        return np.argsort(self.raw(n), kind="stable")

    def sample(self, population: int, k: int) -> np.ndarray:
        """k distinct indices out of range(population), in random order."""
        return self.permutation(population)[: min(k, population)]


class Streams:
    """One stream per key (store, company, ...) for a purpose and day, drawn as if vectorised.

    ``streams.sized(sizes)`` returns a stream whose draws of ``sum(sizes)`` values take the first
    ``sizes[0]`` values from the first key's stream, the next ``sizes[1]`` from the second key's
    stream, and so on. Rows must therefore be grouped by key in key order. What one key draws never
    depends on the other keys, so partitions (stores, companies) can be simulated independently
    and still produce the same data.
    """

    def __init__(self, seed: int, name: str, keys: Any, *prefix: int) -> None:
        self.keys = [int(k) for k in np.asarray(keys).tolist()]
        self._streams = [Stream(seed, name, *prefix, k) for k in self.keys]

    def __len__(self) -> int:
        return len(self._streams)

    def sized(self, sizes: Any) -> Stream:
        sizes = np.asarray(sizes, dtype=np.int64)
        if sizes.size != len(self._streams):
            raise ValueError(f"{sizes.size} group sizes for {len(self._streams)} keys")
        return _GroupedStream(self._streams, sizes)

    def per_key(self) -> Stream:
        """Exactly one value per key and draw."""
        return self.sized(np.ones(len(self._streams), np.int64))


class _GroupedStream(Stream):
    __slots__ = ("_parts", "_sizes", "_total")

    def __init__(self, streams: list[Stream], sizes: np.ndarray) -> None:
        self._parts = streams
        self._sizes = sizes
        self._total = int(sizes.sum())
        self.name = streams[0].name if streams else ""

    def raw(self, n: int) -> np.ndarray:
        if int(n) != self._total:
            raise ValueError(f"grouped stream draws {self._total} values at a time, not {n}")
        if n <= 0:
            return np.empty(0, dtype=np.uint64)
        return np.concatenate([s.raw(int(k)) for s, k in zip(self._parts, self._sizes.tolist())])

    def permutation(self, n: int) -> np.ndarray:  # pragma: no cover - mixes groups
        raise NotImplementedError("permutations are not grouped")

"""Parity between what a recipe's sanitizers/policies do to the UPSTREAM keys and
what the PUBLISHED pack actually holds — checked from fixtures, no conversion.

This is the executable definition of "refactor pur" for the process_component
factorisation: green before a recipe migrates, green after, or the migration
changed the emitted files.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

DtypeMap = Callable[[str], str]

# Safetensors spelling -> mx dtype, to run a recipe's own dtype policy on a record.
MX_DTYPES: dict[str, mx.Dtype] = {
    "F32": mx.float32,
    "F16": mx.float16,
    "BF16": mx.bfloat16,
    "U8": mx.uint8,
}


def dtype_name(dtype: mx.Dtype) -> str:
    """The safetensors spelling of an mx dtype."""
    return next(name for name, candidate in MX_DTYPES.items() if candidate == dtype)


def keep_dtype(name: str) -> str:
    return name


def cast_all_to(target: str) -> DtypeMap:
    return lambda name: target


def cast_f32_to_bf16(name: str) -> str:
    return "BF16" if name == "F32" else name


def sibling_completer(*pairs: tuple[str, str]) -> Callable[[set[str]], set[str]]:
    """A `complete_upstream_keys` that adds back raw keys the harvest reduction drops.

    keep() drops a raw `.ff.net.2.` key (index > 1) but keeps its renamed, index-free
    form in the published record. Each (kept, dropped) pair rebuilds the raw sibling,
    so the real sanitizer still produces the published name.
    """

    def complete(keys: set[str]) -> set[str]:
        return keys | {k.replace(low, high) for k in keys for low, high in pairs if low in k}

    return complete


@dataclass(frozen=True)
class ComponentParity:
    recipe: str
    component: str
    upstream_fixture: str  # e.g. "upstream/void-model.json"
    # Record key inside that fixture; several when upstream shards the component.
    upstream_file: str | tuple[str, ...]
    published_fixture: str  # e.g. "published/void-model-mlx.json"
    published_file: str
    sanitizer: Callable[[str], str | None]
    prefix: str | None  # None: the pack holds bare keys
    dtype_map: DtypeMap = keep_dtype
    finalize_keys: Callable[[set[str]], set[str]] | None = (
        None  # name-level rewrite, e.g. QKV fusion
    )
    complete_upstream_keys: Callable[[set[str]], set[str]] | None = (
        None  # applied to the raw upstream keys BEFORE the sanitizer runs, so any
        #  reconstructed sibling still goes through the real sanitizer instead of
        #  hardcoding its output name — see finalize_keys vs. complete_upstream_keys
        #  in task-4-report.md
    )
    sanitizer_drops_keys: bool = False
    # The raw keys this component is made of, for a file that holds several components
    # or keys the recipe filters out. Also called on key patterns ("blocks.*.w").
    select_keys: Callable[[list[str]], list[str]] | None = None
    # (sanitized key, upstream dtype) -> stored dtype, when the policy reads the key.
    key_dtype: Callable[[str, str], str] | None = None
    # Full stored key -> dtype of tensors the recipe writes outside process_component.
    added_tensors: dict[str, str] = field(default_factory=dict)


def _record(fixture: str, file: str) -> dict:
    data = json.loads((FIXTURES / fixture).read_text())
    assert file in data, f"{fixture} has no record for {file}: {sorted(data)}"
    return data[file]


def _upstream_record(spec: ComponentParity) -> dict:
    """The upstream record, shards merged into one."""
    if isinstance(spec.upstream_file, str):
        return _record(spec.upstream_fixture, spec.upstream_file)
    merged: dict = {"tensor_count": 0, "dtypes": {}, "keys": [], "dtypes_by_pattern": {}}
    for file in spec.upstream_file:
        shard = _record(spec.upstream_fixture, file)
        assert not set(merged["keys"]) & set(shard["keys"]), f"{file} repeats another shard's keys"
        merged["keys"] += shard["keys"]
        merged["tensor_count"] += shard["tensor_count"]
        _add_counts(merged["dtypes"], shard["dtypes"])
        for pattern, counts in shard.get("dtypes_by_pattern", {}).items():
            _add_counts(merged["dtypes_by_pattern"].setdefault(pattern, {}), counts)
    return merged


def _add_counts(total: dict[str, int], counts: dict[str, int]) -> None:
    for name, count in counts.items():
        total[name] = total.get(name, 0) + count


def _component_dtypes(spec: ComponentParity, upstream: dict) -> dict[str, int]:
    """The exact dtype histogram the recipe stores for this component.

    Counted from `dtypes_by_pattern`, which covers every tensor of the file (the
    reduced `keys` do not), so a component sharing its file with others, or a dtype
    that depends on the key, is still compared tensor for tensor.
    """
    patterns = upstream.get("dtypes_by_pattern")
    assert patterns, f"{spec.upstream_fixture}: harvest {spec.upstream_file} with --by-pattern"
    selected = list(patterns) if spec.select_keys is None else spec.select_keys(list(patterns))
    stored: dict[str, int] = {}
    for pattern in selected:
        new_key = spec.sanitizer(pattern)
        if new_key is None:
            continue
        for name, count in patterns[pattern].items():
            target = spec.key_dtype(new_key, name) if spec.key_dtype else spec.dtype_map(name)
            _add_counts(stored, {target: count})
    for name in spec.added_tensors.values():
        _add_counts(stored, {name: 1})
    return stored


def check_parity(spec: ComponentParity) -> None:
    upstream = _upstream_record(spec)
    published = _record(spec.published_fixture, spec.published_file)
    derived = upstream.get("source") == "derived-from-published"

    raw_keys = set(upstream["keys"])
    if spec.complete_upstream_keys is not None:
        raw_keys = spec.complete_upstream_keys(raw_keys)
    if spec.select_keys is not None:
        raw_keys = set(spec.select_keys(sorted(raw_keys)))

    emitted = set()
    for key in raw_keys:
        new_key = spec.sanitizer(key)
        if new_key is None:
            continue
        emitted.add(new_key if spec.prefix is None else f"{spec.prefix}.{new_key}")
    if spec.finalize_keys is not None:
        emitted = spec.finalize_keys(emitted)
    assert not emitted & set(spec.added_tensors), "added_tensors repeats a sanitized key"
    emitted |= set(spec.added_tensors)

    expected = set(published["keys"])
    missing = sorted(expected - emitted)
    extra = sorted(emitted - expected)
    assert not missing and not extra, (
        f"{spec.recipe}/{spec.component}: key set differs from the published pack\n"
        f"  missing from emitted: {missing[:10]}\n  extra in emitted: {extra[:10]}"
    )

    if derived:
        return  # no real upstream record: the key check above is all this fixture can support

    if spec.select_keys is not None or spec.key_dtype is not None or spec.added_tensors:
        stored = _component_dtypes(spec, upstream)
        assert stored == published["dtypes"], (
            f"{spec.recipe}/{spec.component}: dtype histogram {stored} "
            f"!= published {published['dtypes']}"
        )
        assert sum(stored.values()) == published["tensor_count"]
        return

    mapped: dict[str, int] = {}
    for name, count in upstream["dtypes"].items():
        target = spec.dtype_map(name)
        mapped[target] = mapped.get(target, 0) + count
    exact_counts = not spec.sanitizer_drops_keys and spec.finalize_keys is None
    if exact_counts:
        assert mapped == published["dtypes"], (
            f"{spec.recipe}/{spec.component}: dtype histogram {mapped} "
            f"!= published {published['dtypes']}"
        )
        assert upstream["tensor_count"] == published["tensor_count"]
    else:
        assert set(published["dtypes"]) <= set(mapped), (
            f"{spec.recipe}/{spec.component}: published dtypes {set(published['dtypes'])} "
            f"not all producible by the policy ({set(mapped)})"
        )
        assert published["tensor_count"] <= upstream["tensor_count"]

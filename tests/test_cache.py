from dataclasses import replace
from itertools import combinations

import pytest

from silent_traps import KVSlot, check_splice, check_suffix


def test_left_padding_separates_logical_and_physical_positions() -> None:
    assert (
        check_suffix(
            prefix_mask=[0, 1, 1],
            suffix_mask=[1, 1],
            attention_mask=[0, 1, 1, 1, 1],
            position_ids=[2, 3],
            cache_positions=[3, 4],
            readout_index=1,
        )
        == 3
    )


def test_right_padding_preserves_last_live_readout() -> None:
    assert (
        check_suffix(
            prefix_mask=[],
            suffix_mask=[1, 1, 0],
            attention_mask=[1, 1, 0],
            position_ids=[0, 1, 0],
            cache_positions=[0, 1, 2],
            readout_index=1,
        )
        == 1
    )


@pytest.mark.parametrize(
    ("mask", "logical", "physical", "index", "reason"),
    [
        ([1, 1, 0], [2, 0], [2, 3], 0, "attention"),
        ([1, 1, 0, 1], [2, 0], [2, 3], 0, "attention"),
        ([1, 1, 1, 2], [2, 0], [2, 3], 0, "mask bits"),
        ([1, 1, 1, 0], [1, 0], [2, 3], 0, "logical"),
        ([1, 1, 1, 0], [2, 0], [2, 2], 0, "physical"),
        ([1, 1, 1, 0], [2, 0], [2, 3], 1, "last live"),
        ([1, 1, 1, 0], [2], [2, 3], 0, "arrays"),
        ([1, 1, 1, 0], [2, 0], [2], 0, "arrays"),
    ],
)
def test_suffix_errors(
    mask: list[int], logical: list[int], physical: list[int], index: int, reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        check_suffix(
            prefix_mask=[1, 1],
            suffix_mask=[1, 0],
            attention_mask=mask,
            position_ids=logical,
            cache_positions=physical,
            readout_index=index,
        )


def test_no_live_readout() -> None:
    with pytest.raises(ValueError, match="live token"):
        check_suffix(
            prefix_mask=[1],
            suffix_mask=[0],
            attention_mask=[1, 0],
            position_ids=[0],
            cache_positions=[1],
            readout_index=0,
        )


BASE = [KVSlot(i, bytes([i]), bytes([i + 1])) for i in range(4)]
DONOR = [KVSlot(i, bytes([i + 10]), bytes([i + 11])) for i in range(4)]


def test_every_nonempty_patch_both_layouts_and_single_byte_errors() -> None:
    for size in range(1, 5):
        for indices in combinations(range(4), size):
            compact = [DONOR[i] for i in indices]
            assembled = BASE.copy()
            for i, source in zip(indices, compact, strict=True):
                assembled[i] = source
            for donor in (DONOR, compact):
                check_splice(
                    background=BASE, donor=donor, selected=indices, assembled=assembled
                )
                for i, slot in enumerate(assembled):
                    for bad in (replace(slot, value=b"x"), replace(slot, key=b"x")):
                        corrupted = assembled.copy()
                        corrupted[i] = bad
                        region = "selected" if i in indices else "untouched"
                        with pytest.raises(ValueError, match=f"{region} slot {i}"):
                            check_splice(
                                background=BASE,
                                donor=donor,
                                selected=indices,
                                assembled=corrupted,
                            )


@pytest.mark.parametrize("positions", [[], [1, 1], [4], [-1], [2, 1]])
def test_invalid_patches(positions: list[int]) -> None:
    with pytest.raises(ValueError):
        check_splice(background=BASE, donor=DONOR, selected=positions, assembled=BASE)


def test_misaligned_source_or_background() -> None:
    with pytest.raises(ValueError, match="donor"):
        check_splice(background=BASE, donor=[DONOR[1]], selected=[0], assembled=BASE)
    with pytest.raises(ValueError, match="native order"):
        check_splice(background=BASE[::-1], donor=DONOR, selected=[1], assembled=BASE)
    with pytest.raises(ValueError, match="matching"):
        check_splice(background=BASE, donor=DONOR, selected=[1], assembled=BASE[:-1])
    with pytest.raises(ValueError, match="nonempty bytes"):
        KVSlot(0, b"", b"v")

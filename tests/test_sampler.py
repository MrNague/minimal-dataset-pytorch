import pytest

from minimal_dataset import LockFreeSampler


def flatten(sampler):
    return [i for part in sampler.worker_partitions for i in part]


@pytest.mark.parametrize("samples, workers", [(10, 1), (10, 3), (3, 8), (0, 2)])
def test_partitions_cover_every_index_once(samples, workers):
    sampler = LockFreeSampler(samples, workers)

    assert len(sampler.worker_partitions) == workers
    assert sorted(flatten(sampler)) == list(range(samples))


def test_no_shuffle_keeps_order():
    sampler = LockFreeSampler(10, 3, shuffle=False)

    assert flatten(sampler) == list(range(10))
    assert sampler.get_partition(0) == [0, 1, 2]


def test_reshuffle_is_reproducible():
    first = LockFreeSampler(50, 2)
    second = LockFreeSampler(50, 2)
    initial = flatten(first)

    first.reshuffle()
    second.reshuffle()
    assert flatten(first) == flatten(second) != initial

    first.reshuffle(42)
    assert flatten(first) == initial

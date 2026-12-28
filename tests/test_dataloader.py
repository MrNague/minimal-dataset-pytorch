import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch

import minimal_dataset.dataloader as dataloader_module
from minimal_dataset import DataLoader

ROOT = Path(__file__).resolve().parents[1]


class Indexed:
    """Image filled with its index, label equal to the index."""

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return torch.full((1, 2, 2), float(index)), index


class Failing(Indexed):
    def __init__(self, size, error):
        super().__init__(size)
        self.error = error

    def __getitem__(self, index):
        if index == 3:
            raise self.error
        return super().__getitem__(index)


class StringLabels(Indexed):
    def __init__(self, labels):
        super().__init__(len(labels))
        self.labels = labels

    def __getitem__(self, index):
        return torch.zeros(1, 2, 2), self.labels[index]


class Uint8(Indexed):
    def __getitem__(self, index):
        return torch.full((1, 2, 2), 255, dtype=torch.uint8), index


def loader_threads():
    return [t for t in threading.enumerate() if t.name.startswith("dataloader-")]


def seen_labels(batches):
    return sorted(label for _, labels in batches for label in labels.tolist())


@pytest.mark.parametrize("num_workers", [1, 3, 8, 40])
def test_every_sample_once_and_paired(num_workers):
    loader = DataLoader(
        Indexed(23), batch_size=4, num_workers=num_workers, staging_chunk_size=3
    )
    batches = list(loader)

    assert seen_labels(batches) == list(range(23))
    for images, labels in batches:
        assert images[:, 0, 0, 0].long().tolist() == labels.tolist()
    assert not loader_threads()


def test_uint8_is_scaled_to_float():
    images, _ = next(iter(DataLoader(Uint8(4), batch_size=4)))

    assert images.dtype == torch.float32
    assert images.min() == images.max() == 1.0


@pytest.mark.parametrize(
    "drop_last, sizes", [(False, [4, 4, 2]), (True, [4, 4])]
)
def test_drop_last_and_len(drop_last, sizes):
    loader = DataLoader(Indexed(10), batch_size=4, num_workers=2, drop_last=drop_last)

    assert len(loader) == len(sizes)
    assert [len(labels) for _, labels in loader] == sizes


@pytest.mark.parametrize("drop_last", [False, True])
def test_empty_dataset(drop_last):
    loader = DataLoader(Indexed(0), batch_size=4, num_workers=2, drop_last=drop_last)

    assert len(loader) == 0
    assert list(loader) == []


@pytest.mark.parametrize(
    "error", [KeyError("boom"), SystemExit("boom")], ids=["exception", "base"]
)
def test_worker_error_is_reraised(error):
    loader = DataLoader(
        Failing(200, error),
        batch_size=4,
        num_workers=3,
        max_staging_size=4,
        max_batch_queue_size=1,
        staging_chunk_size=2,
    )

    with pytest.raises(type(error)) as caught:
        list(loader)

    assert caught.value is error
    assert "__getitem__" in [entry.name for entry in caught.traceback]
    assert not loader_threads()


def test_stop_iteration_does_not_end_silently():
    loader = DataLoader(Failing(20, StopIteration()), batch_size=4, num_workers=2)

    with pytest.raises(RuntimeError):
        list(loader)


def test_collate_error_is_reraised():
    error = ValueError("bad collate")

    def collate(samples):
        raise error

    loader = DataLoader(
        Indexed(200),
        batch_size=4,
        num_workers=3,
        collate_fn=collate,
        max_staging_size=4,
        staging_chunk_size=2,
    )

    with pytest.raises(ValueError) as caught:
        list(loader)

    assert caught.value is error
    assert not loader_threads()


def small_queues(**kwargs):
    return DataLoader(
        Indexed(100),
        batch_size=4,
        num_workers=4,
        max_staging_size=4,
        max_batch_queue_size=1,
        staging_chunk_size=2,
        **kwargs,
    )


def test_break_stops_threads_and_loader_is_reusable():
    loader = small_queues()

    for _ in loader:
        break

    assert not loader_threads()
    assert seen_labels(loader) == list(range(100))


def test_superseded_iterator():
    loader = small_queues()

    old = iter(loader)
    next(old)
    new = iter(loader)
    first = next(new)

    with pytest.raises(RuntimeError, match="new iteration"):
        next(old)

    old.close()
    del old

    assert seen_labels([first, *new]) == list(range(100))
    assert not loader_threads()


def test_closing_superseded_iterator_keeps_new_one_running():
    loader = small_queues()

    old = iter(loader)
    next(old)
    new = iter(loader)
    first = next(new)
    old.close()

    assert seen_labels([first, *new]) == list(range(100))


@pytest.mark.timeout(120)
def test_interpreter_exits_after_break():
    script = """
import atexit
import threading

# Registered before the library's own hook, so it runs after it.
atexit.register(lambda: print("alive:", sum(
    t.name.startswith("dataloader-") for t in threading.enumerate())))

import torch
from minimal_dataset import DataLoader

class Data:
    def __len__(self):
        return 100

    def __getitem__(self, index):
        return torch.zeros(1), index

def make():
    return DataLoader(Data(), 4, num_workers=4, max_staging_size=4,
                      max_batch_queue_size=1, staging_chunk_size=2)

for _ in make():
    break

# Iterator still open at exit.
held = iter(make())
next(held)
print("done")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=90,
    )

    assert result.returncode == 0, result.stderr
    assert "alive: 0" in result.stdout
    assert "done" in result.stdout


def partitions(loader):
    return [list(p) for p in loader.sampler.worker_partitions]


def test_reshuffle_between_epochs():
    loader = DataLoader(Indexed(40), batch_size=4, num_workers=2)
    initial = partitions(loader)

    list(loader)
    assert partitions(loader) == initial

    list(loader)
    assert partitions(loader) != initial


def test_set_epoch_is_used_exactly():
    first = DataLoader(Indexed(40), batch_size=4, num_workers=2)
    second = DataLoader(Indexed(40), batch_size=4, num_workers=2)
    list(first)

    first.set_epoch(7)
    second.set_epoch(7)
    expected = partitions(second)

    list(first)
    list(second)

    assert partitions(first) == partitions(second) == expected


@pytest.mark.parametrize(
    "labels, expected",
    [(["n01", "n02"], [1, 2]), (["3", "4"], [3, 4])],
)
def test_numeric_string_labels(labels, expected):
    _, collated = next(iter(DataLoader(StringLabels(labels), batch_size=2)))

    assert sorted(collated.tolist()) == expected


@pytest.mark.parametrize("labels", [["cat", "dog"], ["n01", "banana"]])
def test_plain_string_labels(labels):
    _, collated = next(iter(DataLoader(StringLabels(labels), batch_size=2)))

    assert sorted(collated) == sorted(labels)


def test_custom_collate_fn():
    loader = DataLoader(
        Indexed(6),
        batch_size=4,
        collate_fn=lambda samples: [label for _, label in samples],
    )

    assert sorted(sum(loader, [])) == list(range(6))


def test_metrics_json_only_after_complete_epoch(tmp_path):
    loader = small_queues(metrics_dir=str(tmp_path))

    for _ in loader:
        break
    loader._cleanup()
    assert not list(tmp_path.iterdir())

    list(loader)
    (path,) = tmp_path.iterdir()
    assert json.loads(path.read_text())["batches_produced"] == 25

    summary = loader._cleanup()
    assert summary["batches_produced"] == 25
    assert loader._stage_times["collate"]
    assert loader.staging_queue.stats()["put_count"] > 0


def test_error_is_reraised_while_another_worker_is_stuck(monkeypatch):
    monkeypatch.setattr(dataloader_module, "SHUTDOWN_TIMEOUT_S", 0.3)
    release = threading.Event()
    stuck = threading.Event()

    class Stuck(Indexed):
        def __getitem__(self, index):
            if threading.current_thread().name.endswith("-0"):
                stuck.set()
                release.wait()
            elif not release.is_set():
                stuck.wait()
                raise KeyError("bad sample")
            return super().__getitem__(index)

    loader = DataLoader(Stuck(20), batch_size=4, num_workers=2)

    try:
        with pytest.warns(RuntimeWarning, match="abandoned"):
            with pytest.raises(KeyError, match="bad sample"):
                list(loader)

        with pytest.warns(RuntimeWarning, match="abandoned"):
            with pytest.raises(RuntimeError, match="still blocked"):
                list(loader)
    finally:
        release.set()

    assert seen_labels(loader) == list(range(20))


def test_set_epoch_mid_epoch_only_affects_the_next_one():
    loader = DataLoader(Indexed(40), batch_size=4, num_workers=4)
    batches = iter(loader)
    seen = [next(batches)]
    running = loader._partitions
    loader.set_epoch(7)
    assert loader._partitions is running
    seen.extend(batches)
    assert seen_labels(seen) == list(range(40))

    list(loader)
    assert loader._partitions == loader.sampler.worker_partitions
    assert loader._partitions != running


def test_shutdown_from_a_loader_thread_does_not_join_itself():
    holder = []

    class ShutsDown(Indexed):
        def __getitem__(self, index):
            holder[0]._shutdown()
            return super().__getitem__(index)

    holder.append(DataLoader(ShutsDown(8), batch_size=2, num_workers=1))
    with pytest.raises(RuntimeError, match="stopped before the epoch"):
        list(holder[0])
    assert loader_threads() == []

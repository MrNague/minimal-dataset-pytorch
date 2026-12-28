import io

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from minimal_dataset import BaseDataset, DataLoader, ParquetDataset


def jpeg_bytes(size=(10, 12)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (255, 0, 0)).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def parquet_path(tmp_path):
    path = tmp_path / "images.parquet"
    table = pa.table(
        {"image": [jpeg_bytes() for _ in range(3)], "label": [0, 1, 2]}
    )
    pq.write_table(table, path)
    return str(path)


def test_parquet_dataset(parquet_path):
    dataset = ParquetDataset(parquet_path, image_size=(8, 8))

    image, label = dataset[1]

    assert len(dataset) == 3
    assert image.shape == (3, 8, 8)
    assert image.dtype == torch.uint8
    assert label == 1
    with pytest.raises(IndexError):
        dataset[3]


def test_parquet_dataset_transform_and_limit(parquet_path):
    dataset = ParquetDataset(parquet_path, max_samples=2, transform=lambda x: x * 2)

    image, _ = dataset[0]

    assert len(dataset) == 2
    assert image.dtype == torch.float32
    assert 1.9 < image.max() <= 2.0


def test_parquet_through_loader(parquet_path):
    loader = DataLoader(ParquetDataset(parquet_path), batch_size=2, num_workers=2)

    batches = list(loader)

    assert sorted(x for _, labels in batches for x in labels.tolist()) == [0, 1, 2]
    for images, _ in batches:
        assert images.shape[1:] == (3, 64, 64)
        assert 0.0 <= images.min() and images.max() <= 1.0


def test_base_dataset(tmp_path):
    for class_name in ("n01", "n02"):
        folder = tmp_path / class_name
        folder.mkdir()
        for i in range(2):
            Image.new("RGB", (10, 12)).save(folder / f"{i}.png")
        (folder / "notes.txt").write_text("ignored")

    dataset = BaseDataset(str(tmp_path))
    image, label = dataset[0]

    assert len(dataset) == 4
    assert image.shape == (3, 64, 64)
    assert label == "n01"
    assert len(BaseDataset(str(tmp_path), max_samples=3)) == 3

    _, labels = next(iter(DataLoader(dataset, batch_size=4)))
    assert sorted(labels.tolist()) == [1, 1, 2, 2]

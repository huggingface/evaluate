from datasets import Dataset, Features, Image, Value

from evaluate.evaluator.utils import DatasetColumn


def test_dataset_column_does_not_decode_unused_media(tmp_path):
    dataset = Dataset.from_dict(
        {"text": ["an example"], "image": [str(tmp_path / "unused.png")]},
        features=Features({"text": Value("string"), "image": Image()}),
    )
    column = DatasetColumn(dataset, "text")

    assert column[0] == "an example"
    assert list(column) == ["an example"]


def test_dataset_column_keeps_other_input_columns_for_custom_transforms():
    dataset = Dataset.from_dict({"text": ["example"], "prefix": ["an "]})
    dataset = dataset.with_transform(
        lambda rows: {"text": [prefix + text for prefix, text in zip(rows["prefix"], rows["text"])]}
    )

    assert list(DatasetColumn(dataset, "text")) == ["an example"]

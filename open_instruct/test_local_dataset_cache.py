from types import SimpleNamespace

from datasets import Dataset

from open_instruct import dataset_transformation


def test_replacing_local_parquet_changes_transformation_cache_key(tmp_path):
    path = tmp_path / "split.parquet"
    tc = dataset_transformation.TokenizerConfig()
    tc.tokenizer = SimpleNamespace(chat_template="stable")

    def config_hash():
        dc = dataset_transformation.DatasetConfig(str(path), "train", "main")
        return dataset_transformation.compute_config_hash([dc], tc)

    Dataset.from_dict({"prompt": ["first"]}).to_parquet(str(path))
    original = config_hash()
    assert original == config_hash()
    Dataset.from_dict({"prompt": ["other"]}).to_parquet(str(path))
    assert original != config_hash()

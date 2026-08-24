# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from transformers import AutoTokenizer

from examples import run_eval
from nemo_rl.data.datasets import load_eval_dataset
from nemo_rl.data.datasets.eval_datasets.gsm8k import extract_gsm8k_final_answer


@pytest.mark.parametrize(
    ("dataset_name", "uses_response_loader"),
    [
        ("AIME2024", True),
        ("AIME2025", True),
        ("AIME2026", True),
        ("daily-omni", False),
        ("gsm8k", False),
    ],
)
def test_setup_data_uses_response_loader_only_for_migrated_eval_datasets(
    monkeypatch, dataset_name, uses_response_loader
):
    data_config = {"dataset_name": dataset_name, "max_input_seq_length": 2048}
    response_dataset = SimpleNamespace(
        dataset=object(), task_spec=object(), processor=object(), preprocessor=None
    )
    eval_dataset = SimpleNamespace(
        rekeyed_ds=object(), task_spec=object(), processor=object(), preprocessor=None
    )
    response_loader = Mock(return_value=response_dataset)
    eval_loader = Mock(return_value=eval_dataset)

    monkeypatch.setattr(run_eval, "load_response_dataset", response_loader)
    monkeypatch.setattr(run_eval, "load_eval_dataset", eval_loader)
    monkeypatch.setattr(run_eval, "create_env", Mock(return_value=object()))
    monkeypatch.setattr(run_eval, "AllTaskProcessedDataset", Mock())

    run_eval.setup_data(object(), data_config, {"math": {}})

    if uses_response_loader:
        response_loader.assert_called_once_with(data_config)
        eval_loader.assert_not_called()
    else:
        eval_loader.assert_called_once_with(data_config)
        response_loader.assert_not_called()


@pytest.mark.skip(reason="dataset download is flaky")
def test_gpqa_dataset():
    # load the dataset
    data_config = {
        "dataset_name": "gpqa",
        "prompt_file": None,
        "system_prompt_file": None,
    }
    gpqa_dataset = load_eval_dataset(data_config)

    # load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

    # check that the dataset is formatted correctly
    for example in gpqa_dataset.rekeyed_ds.take(5):
        assert "question" in example
        assert "options" in example
        assert "answer" in example

        ## check that applying chat template works as expected
        default_templated = tokenizer.apply_chat_template(
            [{"role": "user", "content": example["question"]}],
            tokenize=False,
            add_generation_prompt=False,
            add_special_tokens=False,
        )

        assert (
            default_templated
            == f"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{example['question']}<|im_end|>\n"
        )


@pytest.mark.skip(reason="dataset download is flaky")
def test_math_dataset():
    # load the dataset
    data_config = {
        "dataset_name": "math",
        "prompt_file": None,
        "system_prompt_file": None,
    }
    math_dataset = load_eval_dataset(data_config)

    # load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

    # check that the dataset is formatted correctly
    for example in math_dataset.rekeyed_ds.take(5):
        assert "problem" in example
        assert "expected_answer" in example

        ## check that applying chat template works as expected
        default_templated = tokenizer.apply_chat_template(
            [{"role": "user", "content": example["problem"]}],
            tokenize=False,
            add_generation_prompt=False,
            add_special_tokens=False,
        )

        assert (
            default_templated
            == f"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{example['problem']}<|im_end|>\n"
        )


@pytest.mark.skip(reason="dataset download is flaky")
def test_mmlu_dataset():
    # load the dataset
    data_config = {
        "dataset_name": "mmlu",
        "prompt_file": None,
        "system_prompt_file": None,
    }
    mmlu_dataset = load_eval_dataset(data_config)

    # load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

    # check that the dataset is formatted correctly
    for example in mmlu_dataset.rekeyed_ds.take(5):
        assert "question" in example
        assert "options" in example
        assert "answer" in example
        assert "subject" in example

        ## check that applying chat template works as expected
        default_templated = tokenizer.apply_chat_template(
            [{"role": "user", "content": example["question"]}],
            tokenize=False,
            add_generation_prompt=False,
            add_special_tokens=False,
        )

        assert (
            default_templated
            == f"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{example['question']}<|im_end|>\n"
        )


def test_gsm8k_dataset_rekeys_without_download(monkeypatch):
    class FakeMapped:
        def __init__(self, rows):
            self._rows = rows

        def __iter__(self):
            return iter(self._rows)

    class FakeDS:
        column_names = ["question", "answer"]

        def map(self, fn, remove_columns=None):
            rows = [
                {
                    "question": "What is 1+1?",
                    "answer": "Add one and one.\n#### 2",
                }
            ]
            return FakeMapped([fn(row) for row in rows])

    def fake_load_dataset(path, name, split):
        assert path == "openai/gsm8k"
        assert name == "main"
        assert split == "test"
        return FakeDS()

    monkeypatch.setattr(
        "nemo_rl.data.datasets.eval_datasets.gsm8k.load_dataset",
        fake_load_dataset,
    )

    data_config = {
        "dataset_name": "gsm8k",
        "split": "test",
        "prompt_file": None,
        "system_prompt_file": None,
    }
    gsm8k_dataset = load_eval_dataset(data_config)
    rows = list(gsm8k_dataset.rekeyed_ds)
    assert len(rows) == 1
    assert rows[0]["problem"] == "What is 1+1?"
    assert rows[0]["expected_answer"] == "2"


def test_extract_gsm8k_final_answer():
    assert extract_gsm8k_final_answer("Add one and one.\n#### 2") == "2"
    assert extract_gsm8k_final_answer("#### 1,234") == "1234"
    assert extract_gsm8k_final_answer("42") == "42"

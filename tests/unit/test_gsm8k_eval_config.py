# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Unit tests for the GSM8K eval config."""

from pathlib import Path

from omegaconf import OmegaConf
from pydantic import TypeAdapter

from nemo_rl.evals.eval import MasterConfig as EvalMasterConfig
from nemo_rl.utils.config import load_config_with_inheritance


def test_gsm8k_eval_config_validates() -> None:
    config_path = (
        Path(__file__).resolve().parents[2] / "examples/configs/evals/gsm8k_eval.yaml"
    )
    assert config_path.is_file(), f"Missing config: {config_path}"

    config = load_config_with_inheritance(str(config_path))
    config_dict = OmegaConf.to_container(config, resolve=True)
    assert isinstance(config_dict, dict)

    adapter = TypeAdapter(EvalMasterConfig)
    adapter.validate_python(config_dict)

    assert config_dict["data"]["dataset_name"] == "gsm8k"
    assert config_dict["data"]["split"] == "test"

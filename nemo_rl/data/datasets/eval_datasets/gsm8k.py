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

"""GSM8K grade-school math eval dataset."""

from typing import Any, Optional

from datasets import load_dataset

from nemo_rl.data import processors
from nemo_rl.data.interfaces import TaskDataSpec


def extract_gsm8k_final_answer(answer: str) -> str:
    """Return the numeric final answer after the GSM8K ``####`` delimiter."""
    if "####" in answer:
        return answer.rsplit("####", 1)[-1].strip().replace(",", "")
    return answer.strip()


class GSM8KDataset:
    """HuggingFace ``openai/gsm8k`` loader for the eval path.

    Rekeys ``question`` / ``answer`` to ``problem`` / ``expected_answer`` so
    ``math_data_processor`` can score grade-school math the same way as MATH.
    ``split`` comes from exemplar YAML (default ``test``); a Hugging Face slice
    such as ``test[:8]`` is valid for a smoke run.
    """

    def __init__(
        self,
        split: str,
        prompt_file: Optional[str] = None,
        system_prompt_file: Optional[str] = None,
    ) -> None:
        ds = load_dataset("openai/gsm8k", "main", split=split)
        self.rekeyed_ds = ds.map(self._rekey, remove_columns=ds.column_names)
        self.task_spec = TaskDataSpec(
            task_name="gsm8k",
            prompt_file=prompt_file,
            system_prompt_file=system_prompt_file,
        )
        self.processor = processors.math_data_processor

    def _rekey(self, data: dict[str, Any]) -> dict[str, str]:
        return {
            "problem": data["question"],
            "expected_answer": extract_gsm8k_final_answer(str(data["answer"])),
        }

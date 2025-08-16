from typing import Tuple

from datasets import Dataset, load_dataset
from transformers import AutoTokenizer


class DatasetProcessor:

    def __init__(self, dataset_name: str, split: str = "train", seed: int = 42, train_range: Tuple[int, int], eval_range: Tuple[int, int]) -> None:
        self.dataset_name = dataset_name
        self.split = split
        self.seed = seed
        self._dataset: Dataset | None = None
        self.train_range = train_range
        self.eval_range = eval_range


    def prepare(
        self,
        tokenizer: AutoTokenizer
    ) -> Tuple[Dataset, Dataset]:
        ds = self._load()
        ds = ds.filter(self._is_valid_example)
        ds = ds.map(
            lambda ex: self._convert_example(ex, tokenizer),
            remove_columns=ds.column_names,
        )
        train_ds = ds.shuffle(seed=self.seed).select(range(*self.train_range))
        eval_ds = ds.shuffle(seed=self.seed).select(range(*self.eval_range))
        return train_ds, eval_ds

    def _load(self) -> Dataset:
        if self._dataset is None:
            self._dataset = load_dataset(self.dataset_name, split=self.split)
            if "conversation" in self._dataset.column_names:
                self._dataset = self._dataset.rename_column("conversation", "messages")
        return self._dataset

    @staticmethod
    def _is_valid_example(example: dict) -> bool:
        msgs = example.get("messages")
        if not (isinstance(msgs, list) and len(msgs) > 2):
            return False
        for msg in msgs[:3]:
            if not (isinstance(msg, dict) and "role" in msg and "content" in msg):
                return False
        return len(msgs[1]["content"]) < 2048 and len(msgs[2]["content"]) < 1024

    @staticmethod
    def _convert_example(example: dict, tokenizer: AutoTokenizer) -> dict:
        messages = example["messages"]
        prompt_msgs = messages[:-1]
        assistant_response = messages[-1]["content"]
        prompt = tokenizer.apply_chat_template(
            prompt_msgs,
            add_generation_prompt=True,
            tokenize=False,
        )
        return {"prompt": prompt, "completion": assistant_response}

import json
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer

class TripleDataset(Dataset):
    def __init__(self, file_path, max_length=128, model_name="bert-base-uncased"):
        self.data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.data.append(json.loads(line))

        # Initialize tokenizer once
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        head = item.get("head", "")
        relation = item.get("relation", "")
        tail = item.get("tail", "")
        label = item.get("label", 0)

        # Build input text like "head relation tail"
        text = f"{head} {relation} {tail}"

        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        # Flatten tensors for batch compatibility
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(label, dtype=torch.float)
        }

def load_local_dataset(file_path, max_length=128, model_name="bert-base-uncased"):
    return TripleDataset(file_path, max_length, model_name)



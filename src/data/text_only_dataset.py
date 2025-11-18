import json
from pathlib import Path
from torch.utils.data import Dataset


class TextOnlyPromptDataset(Dataset):
    """Dataset that surfaces text-only QA prompts."""

    def __init__(self, json_path: str):
        self.path = Path(json_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Text dataset not found at {self.path}")
        with self.path.open("r", encoding="utf-8") as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = (item.get("prompt") or item.get("question") or "").strip()
        answer = (item.get("answer") or "").strip()
        return {
            "source": prompt,
            "image": None,
            "choices": item.get("choices", []) or [],
            "answer_text": answer,
            "metadata": item.get("metadata", {}),
            "id": item.get("id"),
        }

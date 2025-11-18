class TextOnlyPredictionJudge:
    """Placeholder class for future text-only prediction evaluation."""

    def __init__(self, answer_text: str):
        self.answer_text = (answer_text or "").strip()

    def get_reference_token(self, processor):
        if not self.answer_text:
            return None
        tokens = processor.tokenizer(self.answer_text, add_special_tokens=False)['input_ids']
        return tokens[0] if tokens else None

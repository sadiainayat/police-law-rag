"""BGE cross-encoder reranker.

The first-stage searches compare a query with a chunk separately. A cross-encoder reads the query and the chunk
together, which is slower but much better at telling which chunk really answers the question. It runs locally
(no API call); the model is downloaded from Hugging Face on first use.
"""
import logging
import threading

log = logging.getLogger(__name__)


class BGEReranker:
    def __init__(self, model_name="BAAI/bge-reranker-base", max_length=512, batch_size=8):
        self.model_name, self.max_length, self.batch_size = model_name, max_length, batch_size
        self._tokenizer = self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                log.info("Loading reranker %s (first use downloads it)", self.model_name)
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).eval()

    def score(self, query, texts):
        """Relevance in [0, 1] for each text, in the order given."""
        if not texts:
            return []
        import torch

        self._load()
        # Similar lengths per batch means less padding, which is most of the cost on a CPU.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        scores = [0.0] * len(texts)
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                ids = order[start:start + self.batch_size]
                encoded = self._tokenizer([query] * len(ids), [texts[i] for i in ids], padding=True,
                                          truncation="only_second", max_length=self.max_length, return_tensors="pt")
                logits = self._model(**encoded).logits.reshape(-1).float()
                for i, value in zip(ids, torch.sigmoid(logits).tolist()):
                    scores[i] = value
        return scores

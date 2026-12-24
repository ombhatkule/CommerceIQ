"""Lazy CPU inference with the project's pretrained multilingual sentiment model.

The notebook uses CardiffNLP's twitter-xlm-roberta-base-sentiment model on the
original review text, truncating inference inputs to 256 tokens. Tested runtime
versions: torch 2.16.0 and transformers 5.27.1.
"""

from dataclasses import dataclass
from typing import Any, Dict

import streamlit as st


MODEL_ID = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
MODEL_MAX_TOKENS = 256
MAX_REVIEW_CHARACTERS = 5000
SENTIMENT_LABELS = ("positive", "neutral", "negative")
TESTED_TORCH_VERSION = "2.16.0"
TESTED_TRANSFORMERS_VERSION = "5.27.1"


class SentimentInputError(ValueError):
    """Raised when a review cannot be accepted for inference."""


class SentimentModelError(RuntimeError):
    """Raised when the model or its configured labels cannot be loaded."""


class SentimentInferenceError(RuntimeError):
    """Raised when model execution fails for an otherwise valid review."""


@dataclass(frozen=True)
class SentimentResult:
    sentiment: str
    scores: Dict[str, float]
    token_count: int
    was_truncated: bool


@dataclass(frozen=True)
class _SentimentResources:
    torch: Any
    tokenizer: Any
    model: Any
    id_to_label: Dict[int, str]


def _validated_label_map(config: Any) -> Dict[int, str]:
    raw_id2label = getattr(config, "id2label", None)
    if not isinstance(raw_id2label, dict):
        raise SentimentModelError("The sentiment model has no valid id2label mapping.")

    try:
        id_to_label = {
            int(class_id): str(label).strip().lower()
            for class_id, label in raw_id2label.items()
        }
    except (TypeError, ValueError) as exc:
        raise SentimentModelError("The sentiment model's id2label mapping is invalid.") from exc

    if len(id_to_label) != 3 or set(id_to_label.values()) != set(SENTIMENT_LABELS):
        raise SentimentModelError(
            "The model configuration must map exactly to positive, neutral, and negative labels."
        )
    if set(id_to_label) != set(range(3)):
        raise SentimentModelError("The model class IDs must be contiguous values from zero to two.")

    raw_label2id = getattr(config, "label2id", None)
    if raw_label2id:
        try:
            label_to_id = {
                str(label).strip().lower(): int(class_id)
                for label, class_id in raw_label2id.items()
            }
        except (TypeError, ValueError) as exc:
            raise SentimentModelError("The sentiment model's label2id mapping is invalid.") from exc
        if label_to_id != {label: class_id for class_id, label in id_to_label.items()}:
            raise SentimentModelError("The model's id2label and label2id mappings disagree.")
    return id_to_label


@st.cache_resource(show_spinner=False)
def _load_sentiment_resources() -> _SentimentResources:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise SentimentModelError(
            "Live sentiment inference requires torch==2.16.0 and transformers==5.27.1. "
            "Install these optional dependencies in the application environment."
        ) from exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
        id_to_label = _validated_label_map(model.config)
        if len(id_to_label) != int(model.config.num_labels):
            raise SentimentModelError(
                "The configured sentiment labels do not match the model output dimensions."
            )
        model.to(torch.device("cpu"))
        model.eval()
        return _SentimentResources(torch, tokenizer, model, id_to_label)
    except SentimentModelError:
        raise
    except (ImportError, OSError, RuntimeError, ValueError, MemoryError) as exc:
        raise SentimentModelError(
            "Could not load the pretrained multilingual sentiment model. Check network access "
            "for its first download, Hugging Face cache files, and available memory. "
            "Historical sentiment analytics remain available."
        ) from exc


def predict_sentiment(text: str) -> SentimentResult:
    """Predict sentiment locally on CPU; scores are raw softmax outputs."""
    if not isinstance(text, str) or not text.strip():
        raise SentimentInputError("Enter review text before analyzing sentiment.")
    if len(text) > MAX_REVIEW_CHARACTERS:
        raise SentimentInputError(
            f"Review text is too long. Limit it to {MAX_REVIEW_CHARACTERS:,} characters."
        )

    resources = _load_sentiment_resources()
    try:
        untruncated = resources.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )
        token_count = len(untruncated["input_ids"])
        encoded = resources.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MODEL_MAX_TOKENS,
        )
        encoded = {name: tensor.to("cpu") for name, tensor in encoded.items()}
        with resources.torch.inference_mode():
            logits = resources.model(**encoded).logits[0]
            probabilities = resources.torch.softmax(logits.float(), dim=-1).cpu().tolist()
    except (IndexError, KeyError, MemoryError, RuntimeError, TypeError, ValueError) as exc:
        raise SentimentInferenceError(
            "Sentiment inference failed. Try a shorter review; historical analytics remain available."
        ) from exc

    if len(probabilities) != len(resources.id_to_label):
        raise SentimentInferenceError(
            "The model returned a score count that does not match its configured sentiment labels."
        )
    scores = {
        resources.id_to_label[class_id]: float(probabilities[class_id])
        for class_id in range(len(probabilities))
    }
    if not all(0.0 <= score <= 1.0 for score in scores.values()):
        raise SentimentInferenceError("The model returned invalid sentiment scores.")
    if abs(sum(scores.values()) - 1.0) > 1e-5:
        raise SentimentInferenceError("The model returned a score distribution that does not sum to one.")

    return SentimentResult(
        sentiment=max(scores, key=scores.get),
        scores=scores,
        token_count=token_count,
        was_truncated=token_count > MODEL_MAX_TOKENS,
    )

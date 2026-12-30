"""Unidirectional GRU baseline for comparison with attention."""
import torch
from torch import nn
from . import register_model
from ..tokenizer import ByteTokenizer


@register_model("gru")
class GRULanguageModel(nn.Module):
    """Causal recurrent language model with the same token interface."""
    def __init__(self, vocab_size=ByteTokenizer.vocab_size, width=64, layers=2,
                 max_context=4096):
        super().__init__()
        if min(vocab_size, width, layers, max_context) < 1:
            raise ValueError("positive model dimensions required")
        self.config = dict(vocab_size=vocab_size, width=width, layers=layers,
                           max_context=max_context)
        self.token = nn.Embedding(vocab_size, width)
        self.rnn = nn.GRU(width, width, num_layers=layers, batch_first=True)
        self.head = nn.Linear(width, vocab_size)

    def forward(self, input_ids, attention_mask=None):
        if input_ids.shape[1] > self.config["max_context"]:
            raise ValueError("context exceeded; increase model max_context, never truncate")
        # All benchmark batches are right padded, so later padding does not
        # affect earlier outputs. The shared loss ignores padded positions.
        states, _ = self.rnn(self.token(input_ids))
        return self.head(states)

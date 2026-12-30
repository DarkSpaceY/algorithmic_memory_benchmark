"""Small from-scratch decoder-only Transformer baseline (optional PyTorch)."""
import torch
from torch import nn
from . import register_model
from ..tokenizer import ByteTokenizer

@register_model("tiny_transformer")
class TinyTransformer(nn.Module):
    def __init__(self, vocab_size=ByteTokenizer.vocab_size, width=64, heads=4, layers=2, max_context=4096):
        super().__init__()
        if min(vocab_size,width,heads,layers,max_context)<1 or width%heads:
            raise ValueError("positive model dimensions and width divisible by heads required")
        self.config=dict(vocab_size=vocab_size,width=width,heads=heads,layers=layers,max_context=max_context)
        self.token=nn.Embedding(vocab_size,width)
        self.position=nn.Embedding(max_context,width)
        block=nn.TransformerEncoderLayer(width,heads,dim_feedforward=width*4,dropout=0.,batch_first=True,norm_first=True)
        self.blocks=nn.TransformerEncoder(block,layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width);self.head=nn.Linear(width,vocab_size,bias=False)
    def forward(self,input_ids,attention_mask=None):
        length=input_ids.shape[1]
        if length>self.config["max_context"]:raise ValueError("context exceeded; increase model max_context, never truncate")
        x=self.token(input_ids)+self.position(torch.arange(length,device=input_ids.device))
        causal=torch.ones((length,length),device=input_ids.device,dtype=torch.bool).triu(1)
        x=self.blocks(x,mask=causal,src_key_padding_mask=(attention_mask==0) if attention_mask is not None else None)
        return self.head(self.norm(x))

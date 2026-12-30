"""Stable byte-level JSON tokenizer; no training vocabulary and no UNK."""
import json

class ByteTokenizer:
    pad_id, bos_id, sep_id, eos_id, trace_id, answer_id = range(6)
    vocab_size = 262

    @staticmethod
    def dumps(value):
        return json.dumps(value, ensure_ascii=False, separators=(",",":"), sort_keys=True, allow_nan=False)

    def encode(self, text: str):
        return [b+6 for b in text.encode("utf-8")]

    def decode(self, ids):
        if any(i<6 or i>=self.vocab_size for i in ids):
            raise ValueError("decode expects byte IDs only")
        return bytes(i-6 for i in ids).decode("utf-8")

    def prompt(self, sample):
        return [self.bos_id]+self.encode(self.dumps({"task":sample.task,"input":sample.input}))+[self.sep_id]

    def completion(self, sample, supervise_trace=False):
        out=[]
        if supervise_trace and sample.trace is not None:
            out=[self.trace_id]+self.encode(self.dumps(sample.trace))
        return out+[self.answer_id]+self.encode(self.dumps(sample.target))+[self.eos_id]

    def example(self,sample,supervise_trace=False,max_tokens=None):
        prompt=self.prompt(sample); completion=self.completion(sample,supervise_trace)
        ids=prompt+completion
        if max_tokens is not None and len(ids)>max_tokens:
            raise ValueError(f"{sample.task}: {len(ids)} tokens exceed max_tokens={max_tokens}; no truncation")
        return {"input_ids":ids,"labels":[-100]*len(prompt)+completion,"attention_mask":[1]*len(ids),
                "prompt_length":len(prompt),"task":sample.task,"sample":sample}

    def parse_answer(self, completion_ids):
        """Extract JSON between ANSWER and EOS, requiring both delimiters."""
        ids=list(completion_ids)
        if self.answer_id not in ids: raise ValueError("missing answer marker")
        i=ids.index(self.answer_id); j=ids.index(self.eos_id,i+1)
        return json.loads(self.decode(ids[i+1:j]))

"""Answer-only metrics with strict JSON type semantics and per-task aggregation."""
import json
from collections import defaultdict
from .tokenizer import ByteTokenizer

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)

def exact_match(pred,target):
    return float(canonical(pred)==canonical(target))

def token_accuracy(pred,target):
    """Answer byte accuracy with length penalty (position-wise, not edit distance)."""
    a,b=ByteTokenizer().encode(canonical(pred)),ByteTokenizer().encode(canonical(target))
    return sum(x==y for x,y in zip(a,b))/max(len(a),len(b),1)

def recall_at_k(pred,target,k):
    if k<1:raise ValueError("k must be positive")
    p={canonical(x) for x in pred[:k]};t={canonical(x) for x in target}
    return len(p&t)/len(t) if t else float(not p)

def trace_accuracy(pred,target):
    if target is None:return None
    if isinstance(pred,list) and isinstance(target,list):
        return sum(exact_match(a,b) for a,b in zip(pred,target))/max(len(pred),len(target),1) if pred or target else 1.
    return exact_match(pred,target)

class Evaluator:
    def __init__(self):self.rows=defaultdict(list)
    def add(self,sample,pred=None,*,valid=True,trace=None):
        self.rows[sample.task].append({
            "exact_match":exact_match(pred,sample.target) if valid else 0.,
            "token_accuracy":token_accuracy(pred,sample.target) if valid else 0.,
            "valid_json":float(valid),
            **({"trace_accuracy":trace_accuracy(trace,sample.trace) if trace is not None else 0.} if sample.trace is not None else {})})
    def report(self):
        def agg(rows):
            keys={k for row in rows for k in row}
            return {"n":len(rows),**{k:sum(row[k] for row in rows if k in row)/sum(k in row for row in rows) for k in sorted(keys)}}
        per={k:agg(v) for k,v in sorted(self.rows.items())}
        allrows=[r for rows in self.rows.values() for r in rows]
        return {"micro":agg(allrows),"macro_exact_match":sum(v["exact_match"] for v in per.values())/len(per) if per else None,"by_task":per}

def causal_token_accuracy(logits,labels):
    """Teacher-forced next-token accuracy; excludes ignored labels."""
    pred=logits[:,:-1].argmax(-1); target=labels[:,1:]; mask=target!=-100
    n=int(mask.sum().item())
    return int(((pred==target)&mask).sum().item())/n if n else None

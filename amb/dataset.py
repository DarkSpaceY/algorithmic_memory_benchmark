"""Map-style online datasets. Torch is optional for generation/export."""
import json
import random
from dataclasses import replace
from pathlib import Path
from .core import Difficulty, REGISTRY, generate, stable_seed
from .tokenizer import ByteTokenizer
try:
    from torch.utils.data import Dataset as TorchDataset
except ImportError:
    class TorchDataset: pass

# Curated cohorts: only tasks with an operative parameter are included.
OOD_COHORTS={
    "length": ("copy","reverse","repeat_copy","indexed_recall","sorting","binary_search","string_matching","stack","queue","bfs","shortest_path","lis","parity","dyck","anbn","anbncn"),
    "memory": ("associative_recall","mqar","fuzzy_recall","noisy_recall","memory_update","memory_delete"),
    "delay": ("delayed_copy","associative_recall","mqar","noisy_recall"),
    "noise": ("noisy_recall","multi_hop","distractor_recall"),
    "depth": ("multi_hop","boolean_evaluation","function_composition"),
    "updates": ("memory_update","memory_delete","latest_value_recall","historical_recall"),
    "composition": ("function_composition","compositional_commands","unseen_operation_combination","multi_algorithm_pipeline"),
    "vocab": ("copy","reverse","selective_copy","sorting","indexed_recall","mqar"),
    "queries": ("mqar",),
}
OOD_FIELD={"length":"size","memory":"memory","delay":"delay","noise":"noise","depth":"depth","updates":"updates","composition":"composition","vocab":"vocab","queries":"queries"}

class AlgorithmicDataset(TorchDataset):
    """Deterministic per (seed, split, epoch, index); no global RNG mutation."""
    def __init__(self, tasks="core", num_samples=1000, seed=42, split="train",
                 difficulty=None, size_range=(16,128), ood_axis=None, ood_value=None,
                 return_trace=False, supervise_trace=False, max_tokens=None, raw=False):
        self.tasks=tuple(sorted(k for k,v in REGISTRY.items() if v.core)) if tasks=="core" else tuple(sorted(REGISTRY)) if tasks=="all" else (tasks,) if isinstance(tasks,str) else tuple(tasks)
        if not self.tasks or len(set(self.tasks))!=len(self.tasks) or any(t not in REGISTRY for t in self.tasks):raise ValueError("invalid/duplicate tasks")
        self.difficulty=difficulty or Difficulty()
        self.size_range=tuple(size_range)
        if len(self.size_range)!=2 or not 1<=self.size_range[0]<=self.size_range[1]:raise ValueError("bad size_range")
        if num_samples<0:raise ValueError("negative sample count")
        if ood_axis is not None:
            if ood_axis not in OOD_COHORTS or ood_value is None:raise ValueError("invalid OOD axis/value")
            self.tasks=tuple(t for t in self.tasks if t in OOD_COHORTS[ood_axis])
            if not self.tasks:raise ValueError("no tasks support this OOD axis")
        self.num_samples=num_samples;self.seed=seed;self.split=split;self.epoch=0
        self.return_trace=return_trace or supervise_trace;self.supervise_trace=supervise_trace
        self.ood_axis=ood_axis;self.ood_value=ood_value;self.max_tokens=max_tokens;self.raw=raw
        self.tokenizer=ByteTokenizer()
        self._set_order()

    def _set_order(self):
        self.order=list(self.tasks); random.Random(stable_seed(self.seed,self.split,self.epoch,"task_order")).shuffle(self.order)

    def set_epoch(self, epoch):
        if epoch<0:raise ValueError("negative epoch")
        self.epoch=epoch;self._set_order()

    def __len__(self):return self.num_samples

    def sample(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        task=self.order[index%len(self.order)]
        r=random.Random(stable_seed(self.seed,self.split,self.epoch,index,"difficulty"))
        d=replace(self.difficulty,size=r.randint(*self.size_range))
        if self.ood_axis:d=replace(d,**{OOD_FIELD[self.ood_axis]:self.ood_value})
        return generate(task,index=index,seed=self.seed,split=self.split,difficulty=d,
                        return_trace=self.return_trace,epoch=self.epoch)

    def __getitem__(self,index):
        s=self.sample(index)
        return s.as_dict() if self.raw else self.tokenizer.example(s,self.supervise_trace,self.max_tokens)

def collate_batch(batch):
    """Right padding. HF causal-LM labels are unshifted: model shifts internally."""
    import torch
    if not batch:raise ValueError("empty batch")
    n=max(len(b["input_ids"]) for b in batch)
    def padded(key,pad):
        return torch.tensor([b[key]+[pad]*(n-len(b[key])) for b in batch],dtype=torch.long)
    return {"input_ids":padded("input_ids",0),"attention_mask":padded("attention_mask",0),
            "labels":padded("labels",-100),"tasks":[b["task"] for b in batch],
            "prompt_lengths":torch.tensor([b["prompt_length"] for b in batch]),"samples":[b["sample"] for b in batch]}

def make_loader(dataset,batch_size=16,shuffle=False,num_workers=0,seed=42):
    import torch
    return torch.utils.data.DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,num_workers=num_workers,
        collate_fn=collate_batch,generator=torch.Generator().manual_seed(seed),persistent_workers=False)

def from_config(path, split="train", tasks=None, raw=False, return_trace=None):
    cfg=json.loads(Path(path).read_text())
    if split not in cfg["splits"]:raise ValueError(f"unknown split: {split}")
    settings=cfg["splits"][split]
    selected=tasks if tasks is not None else cfg["tasks"]
    if "cohort" in settings:
        base=([k for k,v in REGISTRY.items() if v.core] if selected=="core" else list(REGISTRY) if selected=="all" else [selected] if isinstance(selected,str) else selected)
        selected=[t for t in base if t in OOD_COHORTS[settings["cohort"]]]
    return AlgorithmicDataset(tasks=selected,num_samples=settings["num_samples"],
        seed=cfg["seed"],split=split,difficulty=Difficulty(**cfg["difficulty"]),size_range=cfg["size_range"],
        ood_axis=settings.get("axis"),ood_value=settings.get("value"),raw=raw,
        return_trace=cfg.get("return_trace",False) if return_trace is None else return_trace,
        supervise_trace=cfg.get("supervise_trace",False),max_tokens=cfg.get("max_tokens"))

def export_jsonl(dataset,path):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    with path.open("x",encoding="utf-8") as f:
        for i in range(len(dataset)):
            f.write(json.dumps(dataset.sample(i).as_dict(),ensure_ascii=False,allow_nan=False)+"\n")

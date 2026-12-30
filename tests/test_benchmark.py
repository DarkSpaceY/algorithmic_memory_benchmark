import unittest, json, itertools, math, collections, bisect, tempfile, pathlib
from amb import REGISTRY, Difficulty, generate
from amb.tokenizer import ByteTokenizer
from amb.dataset import AlgorithmicDataset, from_config, OOD_COHORTS, export_jsonl
from amb.metrics import Evaluator, exact_match, token_accuracy, recall_at_k, trace_accuracy

def oracle(t,x):
    """Independent small-instance reference implementations for all core tasks."""
    if t=="copy": return list(x)
    if t=="reverse":return list(reversed(x))
    if t=="repeat_copy":return list(itertools.chain.from_iterable([x["sequence"] for _ in range(x["repeat"])]))
    if t=="delayed_copy":return x["sequence"]
    if t=="indexed_recall":return x["sequence"][x["index"]]
    if t in ("associative_recall","mqar","noisy_recall"):
        m={rec[1]:rec[2] for rec in x["records"] if rec[0]=="kv"}
        y=[m[k] for k in x["queries"]];return y if t=="mqar" else y[0]
    if t=="fuzzy_recall":return next(v for k,v in x["pairs"] if k[:len(x["prefix"])]==x["prefix"])
    if t=="multi_hop":
        q=x["start"];edges=dict(x["edges"])
        for _ in range(x["hops"]):q=edges[q]
        return q
    if t=="selective_copy":return [v for flag,v in x["records"] if flag]
    if t in ("memory_update","memory_delete"):
        for op in reversed(x["ops"][:x["after_operation"]+1]):
            if op[1]==x["query"]:return op[2] if op[0]=="set" else None
        return None
    if t in ("addition","subtraction","multiplication","modulo","gcd"):
        a,b=map(int,x)
        return str({"addition":lambda:a+b,"subtraction":lambda:a-b,"multiplication":lambda:a*b,"modulo":lambda:a%b,"gcd":lambda:math.gcd(a,b)}[t]())
    if t=="sorting":
        a=list(x);out=[]
        while a:
            k=min(a);a.remove(k);out.append(k)
        return out
    if t=="top_k":
        a=x["sequence"][:];out=[]
        for _ in range(x["k"]):
            k=max(a);a.remove(k);out.append(k)
        return out
    if t=="binary_search":
        return next((i for i,a in enumerate(x["sequence"]) if a==x["query"]),-1)
    if t=="string_matching":
        a,b=x["text"],x["pattern"]
        return [i for i in range(len(a)) if all(i+j<len(a) and a[i+j]==v for j,v in enumerate(b))]
    if t in ("longest_common_subsequence","lis"):
        a,b=x if t=="longest_common_subsequence" else (x,None)
        def good(seq):
            if b is None:return all(u<v for u,v in zip(seq,seq[1:]))
            cursor=iter(b);return all(any(y==v for y in cursor) for v in seq)
        return max(k for k in range(len(a)+1) if any(good(seq) for seq in itertools.combinations(a,k)))
    if t in ("stack","queue","priority_queue"):
        s=collections.deque();out=[]
        for op,*args in x["ops"]:
            if op=="push":s.append(args[0])
            elif not s:out.append(None)
            else:
                v=s[-1] if t=="stack" else min(s) if t=="priority_queue" else s[0];out.append(v)
                if op=="pop":
                    if t=="stack":s.pop()
                    elif t=="queue":s.popleft()
                    else:s.remove(v)
        return out
    if t=="hash_table":
        hist=[];out=[]
        for op,*args in x["ops"]:
            if op=="get":
                v=None
                for a in reversed(hist):
                    if a[1]==args[0]:v=a[2] if a[0]=="set" else None;break
                out.append(v)
            else:hist.append([op,*args])
        return out
    if t=="union_find":
        groups=[{i} for i in range(x["n"])];out=[]
        for op,a,b in x["ops"]:
            ga=next(g for g in groups if a in g);gb=next(g for g in groups if b in g)
            if op=="connected":out.append(ga==gb)
            elif ga!=gb:groups.remove(ga);groups.remove(gb);groups.append(ga|gb)
        return out
    if t=="bfs":
        out=[x["start"]];layer=out[:]
        while layer:
            next_layer=[]
            for u in layer:
                for v in sorted(b if a==u else a for a,b in x["edges"] if u in (a,b)):
                    if v not in out:out.append(v);next_layer.append(v)
            layer=next_layer
        return out
    if t=="shortest_path":
        n=x["n"];dist=[math.inf]*n;dist[x["start"]]=0
        for _ in range(n-1):
            new=dist[:]
            for u,v,w in x["edges"]:
                new[u]=min(new[u],dist[v]+w);new[v]=min(new[v],dist[u]+w)
            dist=new
        return dist
    if t=="knapsack":
        return max(sum(v for w,v in choice) for k in range(len(x["items"])+1) for choice in itertools.combinations(x["items"],k) if sum(w for w,v in choice)<=x["capacity"])
    if t=="parity":return x.count(1)%2
    if t=="dyck":
        a=x
        while "()" in a or "[]" in a:a=a.replace("()","").replace("[]","")
        return not a
    if t in ("anbn","anbncn"):
        alphabet="ab" if t=="anbn" else "abc";return any(x=="".join(c*k for c in alphabet) for k in range(1,len(x)+1))
    if t=="boolean_evaluation":
        if type(x)==bool:return x
        op,*args=x;a=[oracle(t,z) for z in args]
        return not a[0] if op=="not" else all(a) if op=="and" else any(a) if op=="or" else sum(a)==1
    if t=="permutation_tracking":
        out=[]
        for final in range(len(x["initial"])):
            i=final
            for a,b in reversed(x["swaps"]):i=b if i==a else a if i==b else i
            out.append(x["initial"][i])
        return out
    if t=="program_trace_prediction":
        a,b=x["initial"]["x"],x["initial"]["y"];out=[]
        for op,k in x["ops"]:
            da,db={"add":(a+k,b),"add_y":(a,b+k),"mul":(a*k,b),"repeat_add_y":(a+k*b,b)}[op]
            a,b=da%x["modulus"],db%x["modulus"];out.append([a,b])
        return out
    if t=="function_composition":
        a=x["sequence"][:]
        for op in x["ops"]:
            if op=="reverse":a=list(reversed(a))
            elif op=="sort":a=sorted(a)
            elif op=="filter_odd":a=list(filter(lambda x:x%2,a))
            elif op=="increment":a=list(map(lambda x:x+1,a))
            elif op=="unique":a=sorted(set(a),key=a.index)
            elif op=="rotate":a=list(collections.deque(a[1:]+a[:1]))
        return a
    raise AssertionError(t)

class BenchmarkTests(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(len(REGISTRY),120)
        self.assertEqual(sum(t.core for t in REGISTRY.values()),40)
        self.assertEqual(set(collections.Counter(t.category for t in REGISTRY.values()).values()),{6})
        self.assertEqual(len({t.category for t in REGISTRY.values()}),20)

    def test_all_tasks_smoke_and_trace(self):
        for task,spec in REGISTRY.items():
            for size in (1,5,16):
                for i in range(5):
                    with self.subTest(task=task,size=size,index=i):
                        d=Difficulty(size=size)
                        a=generate(task,index=i,difficulty=d,return_trace=True);b=generate(task,index=i,difficulty=d)
                        json.dumps(a.as_dict(),allow_nan=False)
                        self.assertEqual(a.input,b.input);self.assertEqual(a.target,b.target)
                        self.assertIsNone(b.trace)
                        if spec.trace:self.assertIsNotNone(a.trace)
                        self.assertEqual(a,generate(task,index=i,difficulty=d,return_trace=True))

    def test_core_oracles(self):
        for task,spec in REGISTRY.items():
            if not spec.core:continue
            for i in range(40):
                with self.subTest(task=task,i=i):
                    s=generate(task,index=i,difficulty=Difficulty(size=1+i%8,depth=1+i%4,composition="ood" if i%2 else "train"))
                    self.assertEqual(s.target,oracle(task,s.input))

    def test_tokenizer(self):
        tok=ByteTokenizer()
        self.assertEqual(tok.decode(tok.encode("算法 λ🙂")),"算法 λ🙂")
        for task in REGISTRY:
            s=generate(task,return_trace=True,difficulty=Difficulty(size=3))
            b=tok.example(s,True)
            self.assertEqual(tok.parse_answer(tok.completion(s,True)),json.loads(tok.dumps(s.target)))
            self.assertEqual(b["labels"][:b["prompt_length"]],[-100]*b["prompt_length"])
            self.assertEqual(b["input_ids"][b["prompt_length"]:],b["labels"][b["prompt_length"]:])
        with self.assertRaises(ValueError):tok.example(generate("copy"),max_tokens=1)

    def test_dataset_and_ood(self):
        base=pathlib.Path(__file__).parents[1]/"configs/default.json"
        counts=[]
        for split in ("train","validation","test"):
            d=from_config(base,split);counts.append(len(d));self.assertEqual(d[5],d[5])
        self.assertEqual(sum(counts),100000)
        d=AlgorithmicDataset(tasks="copy",num_samples=4);s=d.sample(0)
        d.set_epoch(1);self.assertNotEqual(s.input,d.sample(0).input)
        d.set_epoch(0);self.assertEqual(s,d.sample(0))
        for axis in OOD_COHORTS:
            ds=from_config(base,"ood_"+axis)
            self.assertEqual(set(ds.tasks),set(from_config(base,"iid_"+axis).tasks))
            self.assertTrue(set(ds.tasks)<=set(OOD_COHORTS[axis]))
            for i in range(len(ds.tasks)):
                s=ds.sample(i)
                field="size" if axis=="length" else axis
                self.assertEqual(s.metadata["difficulty"][field],ds.ood_value)
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/"samples.jsonl";export_jsonl(d,path)
            self.assertEqual(len(path.read_text().splitlines()),4)

    def test_metrics(self):
        self.assertEqual(exact_match(True,1),0)
        self.assertEqual(token_accuracy([1],[1]),1)
        self.assertEqual(recall_at_k([2,1],[1,2,3],2),2/3)
        self.assertEqual(trace_accuracy([[1],[2]],[[1],[3]]),.5)
        ev=Evaluator();s=generate("copy");ev.add(s,s.target);ev.add(s,valid=False)
        self.assertEqual(ev.report()["micro"]["exact_match"],.5)

    def test_split_reproducibility_and_balance(self):
        a=AlgorithmicDataset(num_samples=80); b=AlgorithmicDataset(num_samples=80,split="test")
        self.assertEqual(set(collections.Counter(a.sample(i).task for i in range(80)).values()),{2})
        self.assertNotEqual(a.sample(0).metadata,b.sample(0).metadata)
        self.assertEqual(a.sample(0),AlgorithmicDataset(num_samples=80).sample(0))

if __name__=="__main__":unittest.main()

from itertools import groupby
from collections import Counter
from ..core import family, values, pack

@family("sequence_memory", "copy reverse repeat_copy delayed_copy indexed_recall n_back",
        core=("copy","reverse","repeat_copy","delayed_copy","indexed_recall"),
        axes={"delayed_copy":("size","vocab","delay")})
def sequence(t,r,d,tr):
    a=values(r,d.size,d.vocab)
    if t=="copy": return pack(a,a)
    if t=="reverse": return pack(a,a[::-1])
    if t=="repeat_copy":
        k=r.randint(2,4); return pack({"sequence":a,"repeat":k},a*k)
    if t=="delayed_copy": return pack({"sequence":a,"delay": ["_"]*d.delay},a)
    if t=="indexed_recall":
        i=r.randrange(len(a)); return pack({"sequence":a,"index":i},a[i])
    k=r.randrange(1,len(a)+1); return pack({"sequence":a,"n_back":k},a[-k])

@family("associative_memory","associative_recall mqar fuzzy_recall noisy_recall multi_hop reverse_association",
        core=("associative_recall","mqar","fuzzy_recall","noisy_recall","multi_hop"),
        axes={"associative_recall":("memory","vocab","delay"),"mqar":("memory","vocab","delay","queries"),"noisy_recall":("memory","vocab","delay","noise"),
              "fuzzy_recall":("memory","vocab"),"multi_hop":("depth","noise"),"reverse_association":("memory",)},
        traces=("multi_hop",))
def association(t,r,d,tr):
    if t=="multi_hop":
        nodes=r.sample(range((d.depth+d.noise+1)*8),d.depth+d.noise+1)
        chain=nodes[:d.depth+1]; edges=[[a,b] for a,b in zip(chain,chain[1:])]
        edges += [[n,n] for n in nodes[d.depth+1:]]; r.shuffle(edges)
        return pack({"edges":edges,"start":chain[0],"hops":d.depth},chain[-1],chain if tr else None)
    keys=r.sample(range(max(d.vocab,d.memory*2)),d.memory)
    if t=="reverse_association":
        vals=r.sample(range(d.memory*4),d.memory); i=r.randrange(d.memory)
        return pack({"pairs":list(map(list,zip(keys,vals))),"value":vals[i]},keys[i])
    vals=values(r,d.memory,d.vocab)
    if t=="fuzzy_recall":
        # Unique prefix + random suffix; query uses exact prefix only.
        i=r.randrange(d.memory)
        pairs=[[[k,*values(r,2,d.vocab)],v] for k,v in zip(keys,vals)]
        return pack({"pairs":pairs,"prefix":[keys[i]]},vals[i])
    pairs=[["kv",k,v] for k,v in zip(keys,vals)]
    pairs += [["noise",r.randrange(d.vocab)] for _ in range(d.noise if t=="noisy_recall" else 0)]
    r.shuffle(pairs)
    q=r.sample(range(d.memory),min(d.queries,d.memory) if t=="mqar" else 1)
    return pack({"records":pairs,"delay":["_"]*d.delay,"queries":[keys[i] for i in q]},
                [vals[i] for i in q] if t=="mqar" else vals[q[0]])

@family("selective_memory","selective_copy masked_recall distractor_recall conditional_recall needle multi_needle",
        core=("selective_copy",),axes={"distractor_recall":("size","noise","vocab"),"multi_needle":("size","memory","vocab")})
def selective(t,r,d,tr):
    a=values(r,d.size,d.vocab)
    if t in ("selective_copy","masked_recall","conditional_recall"):
        mask=[r.randrange(2) for _ in a]; mask[r.randrange(len(a))]=1
        if t=="conditional_recall": return pack({"sequence":a,"condition":"even"},[x for x in a if x%2==0])
        if t=="masked_recall": return pack({"sequence":a,"indices":[i for i,m in enumerate(mask) if m]},[x for x,m in zip(a,mask) if m])
        return pack({"records":list(map(list,zip(mask,a)))},[x for x,m in zip(a,mask) if m])
    k=min(d.memory,len(a)) if t=="multi_needle" else 1
    hits=r.sample(range(len(a)),k); needles={i:j for j,i in enumerate(hits)}
    rec=[["needle",needles[i],x] if i in needles else ["noise",x] for i,x in enumerate(a)]
    if t=="distractor_recall": rec += [["noise",x] for x in values(r,d.noise,d.vocab)]
    return pack({"records":rec,"query":list(range(k))},[a[i] for i in hits] if k>1 or t=="multi_needle" else a[hits[0]])

@family("dynamic_memory","memory_write memory_update memory_delete latest_value_recall historical_recall variable_binding",
        core=("memory_update","memory_delete"),
        axes={t:("memory","vocab","updates") for t in ("memory_write","memory_update","memory_delete","latest_value_recall","historical_recall","variable_binding")},
        traces=("memory_write","memory_update","memory_delete","latest_value_recall","historical_recall","variable_binding"))
def dynamic(t,r,d,tr):
    keys=list(range(d.memory)); state={}; ops=[]; history=[]
    def write(op):
        ops.append(op)
        if op[0]=="set": state[op[1]]=op[2]
        elif op[0]=="del": state.pop(op[1],None)
        else: state[op[1]]=state[op[2]]
        history.append(state.copy())
    for k in keys: write(["set",k,r.randrange(d.vocab)])
    q=r.choice(keys)
    if t!="memory_write":
        for _ in range(d.updates): write(["set",r.choice(keys),r.randrange(d.vocab)])
    if t=="memory_update" or t=="latest_value_recall": write(["set",q,(state[q]+1)%d.vocab])
    if t=="memory_delete": write(["del",q])
    if t=="variable_binding": write(["bind",q,r.choice(keys)])
    at=r.randrange(len(ops)) if t=="historical_recall" else len(ops)-1
    return pack({"ops":ops,"query":q,"after_operation":at},history[at].get(q),
                [sorted(s.items()) for s in history] if tr else None)

@family("compression_memory","sequence_compression run_length_encoding frequency_summary set_representation pattern_completion lossy_recall")
def compression(t,r,d,tr):
    a=values(r,d.size,d.vocab)
    if t=="sequence_compression":
        runs=[]; out=[]
        for _ in range(d.size):
            x=r.randrange(d.vocab); n=r.randint(1,4); runs.append([x,n]); out.extend([x]*n)
        return pack({"runs":runs},out)
    if t=="run_length_encoding": return pack(a,[[k,len(list(g))] for k,g in groupby(a)])
    if t=="frequency_summary": return pack(a,[[k,v] for k,v in sorted(Counter(a).items())])
    if t=="set_representation": return pack(a,sorted(set(a)))
    if t=="pattern_completion":
        pattern=values(r,max(1,d.size//4),d.vocab); return pack({"prefix":pattern*2,"period":len(pattern),"count":len(pattern)*3},pattern*3)
    k=r.randint(1,len(a)); return pack({"sequence":a,"keep_last":k},a[-k:])

@family("episodic_memory","temporal_order_recall event_recall source_memory first_occurrence last_occurrence context_dependent_recall")
def episodic(t,r,d,tr):
    a=values(r,d.size,d.vocab); i=r.randrange(len(a)); q=a[i]
    if t=="first_occurrence": return pack({"events":a,"query":q},a.index(q))
    if t=="last_occurrence": return pack({"events":a,"query":q},len(a)-1-a[::-1].index(q))
    if t=="temporal_order_recall":
        j=r.randrange(len(a)); return pack({"events":[[k,x] for k,x in enumerate(a)],"ids":[i,j]},(i>j)-(i<j))
    if t=="source_memory":
        rec=[[k,r.randrange(4),x] for k,x in enumerate(a)]
        return pack({"events":rec,"event_id":i},rec[i][1])
    if t=="context_dependent_recall":
        rec=[[k//4,k%4,x] for k,x in enumerate(a)]
        return pack({"events":rec,"query":rec[i][:2]},a[i])
    return pack({"events":[[k,x] for k,x in enumerate(a)],"event_id":i},q)

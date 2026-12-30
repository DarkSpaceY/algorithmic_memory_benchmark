from itertools import product
from collections import deque
from ..core import family, values, pack

@family("formal_language","parity modulo_counting dyck anbn anbncn regular_language",
        core=("parity","dyck","anbn","anbncn"),
        axes={t:("size",) for t in ("parity","modulo_counting","dyck","anbn","anbncn","regular_language")},
        traces=("dyck","regular_language"))
def language(t,r,d,tr):
    n=d.size
    if t in ("parity","modulo_counting"):
        a=values(r,n,2); k=2 if t=="parity" else r.randint(2,7)
        return pack(a if t=="parity" else {"sequence":a,"modulus":k},sum(a)%k)
    if t in ("anbn","anbncn"):
        alphabet="ab" if t=="anbn" else "abc"; k=r.randint(1,n)
        s=list("".join(c*k for c in alphabet))
        if r.random()<.5: s[r.randrange(len(s))]=r.choice(alphabet)
        a="".join(s); k=len(a)//len(alphabet); return pack(a,a=="".join(c*k for c in alphabet) and k>0)
    if t=="dyck":
        # create balanced sequence with both nesting and concatenation, then corrupt some
        opens="(["; closes=")]"; s=[]; stack=[]; remaining=n
        while remaining or stack:
            if remaining and (not stack or r.random()<.65):
                i=r.randrange(2); stack.append(i); s.append(opens[i]); remaining-=1
            else: s.append(closes[stack.pop()])
        if r.random()<.5: s[r.randrange(len(s))]=r.choice(opens+closes)
        stack=[]; ok=True; trace=[]
        for c in s:
            if c in opens: stack.append(opens.index(c))
            elif not stack or stack[-1]!=closes.index(c): ok=False; break
            else: stack.pop()
            if tr: trace.append(stack[:])
        return pack("".join(s),ok and not stack,trace if tr else None)
    transitions=[[r.randrange(4) for _ in range(2)] for _ in range(4)]; a=values(r,n,2); state=0; trace=[state]
    for x in a: state=transitions[state][x]; trace.append(state)
    return pack({"transitions":transitions,"start":0,"accept":[1,3],"sequence":a},state in (1,3),trace if tr else None)

@family("logical_reasoning","boolean_evaluation propositional_logic deductive_reasoning inductive_reasoning transitive_reasoning constraint_reasoning",
        core=("boolean_evaluation",),traces=("deductive_reasoning","transitive_reasoning"),
        axes={"boolean_evaluation":("depth",),"propositional_logic":("depth",),"deductive_reasoning":("depth",),"transitive_reasoning":("depth",)})
def logic(t,r,d,tr):
    if t in ("boolean_evaluation","propositional_logic"):
        # Prefix expression encoded as nested JSON. Propositional variables supplied with assignments.
        env={str(i):bool(r.randrange(2)) for i in range(6)}
        def expr(depth):
            if not depth or r.random()<.15:
                if t=="propositional_logic": k=r.choice(list(env)); return ["var",k],env[k]
                v=bool(r.randrange(2));return v,v
            op=r.choice(["and","or","xor","not"]); a,x=expr(depth-1)
            if op=="not":return [op,a],not x
            b,y=expr(depth-1); return [op,a,b],{"and":x and y,"or":x or y,"xor":x!=y}[op]
        e,y=expr(min(d.depth,10))
        return pack({"expression":e,"variables":env} if t=="propositional_logic" else e,y)
    if t in ("deductive_reasoning","transitive_reasoning"):
        nodes=r.sample(range((d.depth+3)*4),d.depth+3)
        edges=[[a,b] for a,b in zip(nodes[:d.depth],nodes[1:d.depth+1])]
        edges.append(nodes[-2:]); r.shuffle(edges); start=nodes[0]; q=r.choice(nodes[1:]); reached={start}; trace=[]
        while 1:
            new=reached|{v for u,v in edges if u in reached}
            if new==reached:break
            reached=new
            if tr:trace.append(sorted(reached))
        return pack({"implications" if t=="deductive_reasoning" else "edges":edges,"start":start,"query":q},q in reached,trace if tr else None)
    if t=="inductive_reasoning":
        # Explicit finite family removes arbitrary extrapolation ambiguity.
        slope=r.randint(1,9); b=r.randint(-5,5); points=r.sample(range(20),min(max(2,d.size),19)+1)
        return pack({"family":"integer_linear","examples":[[x,slope*x+b] for x in points[:-1]],"query":points[-1]},slope*points[-1]+b)
    n=min(max(2,d.size),8); hidden=values(r,n,2); constraints=[]
    for _ in range(n*2):
        i,j=r.sample(range(n),2); constraints.append([i,j,hidden[i]^hidden[j]])
    if r.random()<.5: constraints.append([0,0,1])
    y=any(all(bits[i]^bits[j]==v for i,j,v in constraints) for bits in product(range(2),repeat=n))
    return pack({"n":n,"xor_constraints":constraints},y)

@family("state_tracking","finite_state_machine counter_tracking entity_tracking permutation_tracking object_swapping group_composition",
        core=("permutation_tracking",),traces=("finite_state_machine","counter_tracking","entity_tracking","permutation_tracking","object_swapping","group_composition"),
        axes={t:("size","memory") for t in ("entity_tracking","permutation_tracking","object_swapping","group_composition")})
def state(t,r,d,tr):
    n=max(2,d.memory); trace=[]
    if t=="finite_state_machine":
        table=[[r.randrange(n) for _ in range(3)] for _ in range(n)]; seq=values(r,d.size,3); s=0
        for a in seq:s=table[s][a];trace.append(s) if tr else None
        return pack({"table":table,"start":0,"sequence":seq},s,trace if tr else None)
    if t=="counter_tracking":
        ops=[r.randint(-5,5) for _ in range(d.size)]; s=0
        for a in ops:s+=a;trace.append(s) if tr else None
        return pack({"start":0,"increments":ops},s,trace if tr else None)
    if t=="entity_tracking":
        s=values(r,n,d.vocab); initial=s[:]; ops=[]
        for _ in range(d.size):
            i=r.randrange(n); x=r.randrange(d.vocab); ops.append([i,x]);s[i]=x
            if tr:trace.append(s[:])
        q=r.randrange(n);return pack({"initial":initial,"assignments":ops,"query":q},s[q],trace if tr else None)
    if t=="group_composition":
        s=0; ops=values(r,d.size,n)
        for a in ops:s=(s+a)%n;trace.append(s) if tr else None
        return pack({"group":"cyclic_add","modulus":n,"elements":ops},s,trace if tr else None)
    s=list(range(n)); r.shuffle(s); initial=s[:];ops=[]
    for _ in range(d.size):
        i,j=r.sample(range(n),2); ops.append([i,j]); s[i],s[j]=s[j],s[i]
        if tr:trace.append(s[:])
    q=r.randrange(n)
    return pack({"initial":initial,"swaps":ops,**({"query_position":q} if t=="object_swapping" else {})},s[q] if t=="object_swapping" else s,trace if tr else None)

@family("program_execution","assignment_execution conditional_execution loop_execution nested_loop recursion program_trace_prediction",
        core=("program_trace_prediction",),traces=("assignment_execution","conditional_execution","loop_execution","nested_loop","recursion"),
        axes={t:("size","depth") for t in ("loop_execution","nested_loop","recursion","program_trace_prediction")})
def program(t,r,d,tr):
    x,y=r.randint(1,9),r.randint(1,9); initial={"x":x,"y":y}; ops=[]; trace=[]
    if t=="recursion":
        n=min(d.size,128); out=1
        for i in range(1,n+1):out*=i;trace.append(str(out)) if tr else None
        return pack({"function":"factorial","base_case":"f(0)=1","recurrence":"f(n)=n*f(n-1)","n":n},str(out),trace if tr else None)
    for _ in range(d.size):
        k=r.randint(1,5)
        if t=="assignment_execution": op=["add",k];x+=k
        elif t=="conditional_execution":
            op=["if_x_even_add_else_sub",k];x=x+k if x%2==0 else x-k
        elif t=="nested_loop":
            a,b=max(1,min(d.depth,16)),k; op=["nested_add",a,b,y];x+=a*b*y
        elif t=="loop_execution":
            op=["repeat_add_y",k];x+=k*y
        else:
            op=r.choice([["add",k],["add_y",k],["mul",k],["repeat_add_y",k]])
            if op[0]=="add":x+=k
            elif op[0]=="add_y":y+=k
            elif op[0]=="mul":x*=k
            else:x+=k*y
            # Bound values by explicit modulo for long traces.
            x%=1000003;y%=1000003
        ops.append(op);trace.append([x,y])
    target=trace if t=="program_trace_prediction" else x
    return pack({"initial":initial,"ops":ops,**({"modulus":1000003} if t=="program_trace_prediction" else {})},target,
                (None if t=="program_trace_prediction" else trace) if tr else None)

def apply_seq(a,op):
    if op=="reverse": return a[::-1]
    if op=="sort": return sorted(a)
    if op=="filter_odd": return [v for v in a if v%2]
    if op=="unique": return list(dict.fromkeys(a))
    if op=="increment": return [v+1 for v in a]
    if op=="rotate": return a[1:]+a[:1]
    raise ValueError(op)

@family("compositional_generalization","function_composition nested_expression compositional_commands unseen_operation_combination recursive_composition multi_algorithm_pipeline",
        core=("function_composition",), traces=("function_composition","nested_expression","compositional_commands","unseen_operation_combination","recursive_composition","multi_algorithm_pipeline"),
        axes={t:("size","vocab","depth","composition") for t in ("function_composition","compositional_commands","unseen_operation_combination","recursive_composition","multi_algorithm_pipeline")})
def compose(t,r,d,tr):
    if t=="nested_expression":
        x=r.randrange(d.vocab); e=x; trace=[]
        for _ in range(d.depth):
            a=r.randrange(d.vocab);op=r.choice(["add","mul","sub"]); e=[op,e,a]; x={"add":x+a,"mul":x*a,"sub":x-a}[op];trace.append(x)
        return pack(e,x,trace if tr else None)
    a=values(r,d.size,d.vocab)
    # Disjoint adjacent pairs across splits: train alternates within two groups, OOD crosses groups.
    groups=[["sort","reverse","filter_odd"],["unique","increment","rotate"]]
    g=r.randrange(2); ops=[]
    count=max(2,min(d.depth,64)) if t!="compositional_commands" else max(2,min(d.depth+1,64))
    for i in range(count):
        ops.append(r.choice(groups[g if d.composition=="train" else (g+i)%2]))
    if t=="recursive_composition":
        # repeat the selected function pipeline twice (same semantics as explicit composition).
        ops*=2
    out=a; trace=[]
    for op in ops:
        out=apply_seq(out,op)
        if tr: trace.append(out)
    return pack({"sequence":a,"ops":ops},out,trace if tr else None)

@family("in_context_learning","linear_regression polynomial_regression symbol_mapping rule_induction pattern_extrapolation few_shot_classification")
def icl(t,r,d,tr):
    if t=="symbol_mapping":
        n=max(2,d.memory); p=r.sample(range(n),n);q=r.randrange(n)
        return pack({"examples":[[i,v] for i,v in enumerate(p)],"query":q},p[q])
    if t=="few_shot_classification":
        boundary=r.randint(1,9); inv=r.randrange(2)
        q=r.choice([-3,-2,-1,10,11,12]); return pack({"examples":[[x,int(x>=boundary)^inv] for x in range(10)],"query":q,"family":"threshold_on_integer_0_to_9_with_binary_label_flip"},int(q>=boundary)^inv)
    if t=="pattern_extrapolation":
        n=max(1,d.depth); p=values(r,n,d.vocab)
        return pack({"examples":p*3,"period":n,"continuation_length":n},p)
    degree=2 if t=="polynomial_regression" else 1; co=[r.randint(-5,5) for _ in range(degree+1)]
    def f(x):return sum(v*x**i for i,v in enumerate(co))
    n=max(degree+1,min(d.size,50)); xs=r.sample(range(-100,101),n+1)
    return pack({"family":"polynomial","max_degree":degree,"examples":[[x,f(x)] for x in xs[:-1]],"query":xs[-1]},f(xs[-1]))

@family("spatial_geometric","grid_navigation maze_solving coordinate_tracking rotation_reflection convex_hull segment_intersection",
        axes={"maze_solving":("size",),"convex_hull":("size","vocab"),"segment_intersection":("vocab",)})
def spatial(t,r,d,tr):
    if t in ("grid_navigation","coordinate_tracking"):
        p=[0,0]; moves=[[1,0],[-1,0],[0,1],[0,-1]]; ops=[r.choice(moves) for _ in range(d.size)]
        for dx,dy in ops:p[0]+=dx;p[1]+=dy
        return pack({"start":[0,0],"moves":ops},p)
    if t=="rotation_reflection":
        p=[r.randrange(d.vocab),r.randrange(d.vocab)];out=p[:];ops=[]
        for _ in range(d.size):
            op=r.choice(["rotate_ccw_90","reflect_x_axis"]);ops.append(op);x,y=out;out=[-y,x] if op.startswith("rotate") else [x,-y]
        return pack({"point":p,"ops":ops},out)
    if t=="maze_solving":
        n=max(2,min(d.size,64)); grid=[[int(r.random()<.3) for _ in range(n)] for _ in range(n)]
        grid[0][0]=grid[-1][-1]=0; q=deque([(0,0,0)]);seen={(0,0)};out=-1
        while q:
            x,y,dist=q.popleft()
            if (x,y)==(n-1,n-1):out=dist;break
            for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                a,b=x+dx,y+dy
                if 0<=a<n and 0<=b<n and not grid[a][b] and (a,b) not in seen:seen.add((a,b));q.append((a,b,dist+1))
        return pack({"grid":grid,"start":[0,0],"goal":[n-1,n-1]},out)
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    if t=="convex_hull":
        pts=sorted(set((r.randrange(d.vocab),r.randrange(d.vocab)) for _ in range(d.size)))
        def half(seq):
            h=[]
            for p in seq:
                while len(h)>=2 and cross(h[-2],h[-1],p)<=0:h.pop()
                h.append(p)
            return h
        h=pts if len(pts)<=1 else half(pts)[:-1]+half(reversed(pts))[:-1]
        return pack([list(p) for p in pts],[list(p) for p in h])
    a,b,c,e=[values(r,2,d.vocab) for _ in range(4)]
    def on(a,b,p):return cross(a,b,p)==0 and all(min(a[i],b[i])<=p[i]<=max(a[i],b[i]) for i in range(2))
    p,q,u,v=cross(a,b,c),cross(a,b,e),cross(c,e,a),cross(c,e,b)
    y=(p*q<0 and u*v<0) or on(a,b,c) or on(a,b,e) or on(c,e,a) or on(c,e,b)
    return pack([a,b,c,e],y)

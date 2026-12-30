"""Classical compute tasks. All index conventions are zero-based."""
from collections import deque
from itertools import permutations, product, combinations
from math import gcd
import heapq
from ..core import family, values, pack

@family("arithmetic","addition subtraction multiplication division modulo gcd",
        core=("addition","subtraction","multiplication","modulo","gcd"),
        axes={t:("size",) for t in ("addition","subtraction","multiplication","division","modulo","gcd")}, traces=("gcd",))
def arithmetic(t,r,d,tr):
    # decimal digit count, bounded to avoid interpreter conversion limits
    n=min(d.size,256); a,b=[r.randrange(10**(n-1),10**n) for _ in range(2)]
    if t=="gcd":
        x,y=a,b; steps=[]
        while y: steps.append([str(x),str(y),str(x%y)]); x,y=y,x%y
        return pack([str(a),str(b)],str(x),steps if tr else None)
    y={"addition":lambda:a+b,"subtraction":lambda:a-b,"multiplication":lambda:a*b,
       "division":lambda:a//b,"modulo":lambda:a%b}[t]()
    return pack([str(a),str(b)],str(y))

@family("sorting_search","sorting argsort top_k linear_search binary_search kth_order_statistic",
        core=("sorting","top_k","binary_search"), traces=("sorting","binary_search"))
def ordering(t,r,d,tr):
    a=values(r,d.size,d.vocab); k=r.randint(1,len(a)); q=r.choice(a) if r.random()<.75 else d.vocab
    if t=="sorting":
        b=a[:]; steps=[]
        if tr:
            for i in range(1,len(b)):
                j=i
                while j and b[j]<b[j-1]: b[j],b[j-1]=b[j-1],b[j]; j-=1
                steps.append(b[:])
        else: b.sort()
        return pack(a,b,steps if tr else None)
    if t=="argsort": return pack(a,sorted(range(len(a)),key=lambda i:(a[i],i)))
    if t=="top_k": return pack({"sequence":a,"k":k},sorted(a,reverse=True)[:k])
    if t=="kth_order_statistic": return pack({"sequence":a,"k":k},sorted(a)[k-1])
    if t=="linear_search": return pack({"sequence":a,"query":q},a.index(q) if q in a else -1)
    a.sort(); lo,hi=0,len(a); steps=[]
    while lo<hi:
        m=(lo+hi)//2; steps.append([lo,hi,m])
        if a[m]<q: lo=m+1
        else: hi=m
    return pack({"sequence":a,"query":q},lo if lo<len(a) and a[lo]==q else -1,steps if tr else None)

def lcs_table(a,b):
    dp=[[0]*(len(b)+1) for _ in range(len(a)+1)]
    for i,x in enumerate(a,1):
        for j,y in enumerate(b,1):
            dp[i][j]=dp[i-1][j-1]+1 if x==y else max(dp[i-1][j],dp[i][j-1])
    return dp

@family("string_algorithms","string_matching kmp longest_common_prefix edit_distance palindrome_detection longest_common_subsequence",
        core=("string_matching","longest_common_subsequence"),traces=("kmp","edit_distance","longest_common_subsequence"))
def strings(t,r,d,tr):
    a=values(r,d.size,d.vocab); b=values(r,max(1,d.size//3),d.vocab)
    if t in ("string_matching","kmp"):
        if r.random()<.7:
            i=r.randrange(len(a)-len(b)+1); b=a[i:i+len(b)]
        if t=="string_matching": return pack({"text":a,"pattern":b},[i for i in range(len(a)-len(b)+1) if a[i:i+len(b)]==b])
        pi=[0]*len(b)
        for i in range(1,len(b)):
            j=pi[i-1]
            while j and b[i]!=b[j]: j=pi[j-1]
            if b[i]==b[j]: j+=1
            pi[i]=j
        j=0; found=[]; steps=[]
        for i,x in enumerate(a):
            while j and x!=b[j]: j=pi[j-1]
            if x==b[j]: j+=1
            if j==len(b): found.append(i-j+1); j=pi[j-1]
            if tr: steps.append(j)
        return pack({"text":a,"pattern":b},found,{"prefix":pi,"matched_prefix_after_step":steps} if tr else None)
    if t=="longest_common_prefix":
        k=r.randrange(len(b)+1); b[:k]=a[:k]; i=0
        while i<min(len(a),len(b)) and a[i]==b[i]: i+=1
        return pack([a,b],a[:i])
    if t=="palindrome_detection":
        if r.random()<.5: a=a[:(len(a)+1)//2]+a[:len(a)//2][::-1]
        return pack(a,a==a[::-1])
    if t=="longest_common_subsequence":
        dp=lcs_table(a,b); return pack([a,b],dp[-1][-1],dp if tr else None)
    dp=[list(range(len(b)+1))]+[[i]+[0]*len(b) for i in range(1,len(a)+1)]
    for i,x in enumerate(a,1):
        for j,y in enumerate(b,1):
            dp[i][j]=min(dp[i-1][j]+1,dp[i][j-1]+1,dp[i-1][j-1]+(x!=y))
    return pack([a,b],dp[-1][-1],dp if tr else None)

@family("data_structures","stack queue deque priority_queue hash_table union_find",
        core=("stack","queue","priority_queue","hash_table","union_find"),
        traces=("stack","queue","deque","priority_queue","hash_table","union_find"))
def structures(t,r,d,tr):
    ops=[]; out=[]; trace=[]
    if t=="union_find":
        n=max(2,d.memory); groups=list(range(n))
        for _ in range(d.size):
            a,b=r.randrange(n),r.randrange(n)
            if r.random()<.6:
                ops.append(["union",a,b]); u,v=groups[a],groups[b]; groups=[min(u,v) if g in (u,v) else g for g in groups]
            else: ops.append(["connected",a,b]); out.append(groups[a]==groups[b])
            if tr: trace.append(groups[:])
        return pack({"n":n,"ops":ops},out,trace if tr else None)
    if t=="hash_table":
        s={}
        for _ in range(d.size):
            k=r.randrange(d.memory); op=r.choice(["set","get","del"])
            if op=="set": v=r.randrange(d.vocab); ops.append([op,k,v]); s[k]=v
            elif op=="get": ops.append([op,k]); out.append(s.get(k))
            else: ops.append([op,k]); s.pop(k,None)
            if tr: trace.append([[k,v] for k,v in sorted(s.items())])
    else:
        s=[]
        for _ in range(d.size):
            op=r.choice(["push","pop","peek"]+["push_left","pop_right"]*(t=="deque"))
            if op.startswith("push"):
                v=r.randrange(d.vocab); ops.append([op,v])
                if op=="push_left": s.insert(0,v)
                elif t=="priority_queue": heapq.heappush(s,v)
                else: s.append(v)
            else:
                ops.append([op]); i=-1 if t=="stack" or op=="pop_right" else 0
                if not s: out.append(None)
                elif op=="peek": out.append(s[i])
                elif t=="priority_queue": out.append(heapq.heappop(s))
                else: out.append(s.pop(i))
            if tr: trace.append(sorted(s) if t=="priority_queue" else s[:])
    return pack({"ops":ops},out,trace if tr else None)

def random_graph(r,n,directed=False,dag=False):
    # sparse random graph with deterministic neighbor ordering
    edges=set()
    for _ in range(2*n):
        if n<2: break
        u,v=r.sample(range(n),2)
        if not directed or dag: u,v=sorted((u,v))
        edges.add((u,v))
    return sorted(edges)

def adjacency(n,edges,directed=False):
    adj=[[] for _ in range(n)]
    for u,v in edges:
        adj[u].append(v)
        if not directed: adj[v].append(u)
    return [sorted(x) for x in adj]

def walk(adj,start,dfs=False):
    seen=set(); out=[]; q=deque([start])
    while q:
        u=q.pop() if dfs else q.popleft()
        if u in seen: continue
        seen.add(u); out.append(u); q.extend(reversed(adj[u]) if dfs else adj[u])
    return out

@family("graph_algorithms","bfs dfs shortest_path minimum_spanning_tree topological_sort connected_components",
        core=("bfs","shortest_path"),axes={t:("size",) for t in ("bfs","dfs","shortest_path","minimum_spanning_tree","topological_sort","connected_components")},
        traces=("bfs","dfs","shortest_path","minimum_spanning_tree","topological_sort"))
def graphs(t,r,d,tr):
    n=max(2,d.size); edges=random_graph(r,n,dag=t=="topological_sort"); adj=adjacency(n,edges,t=="topological_sort")
    x={"n":n,"edges":[list(e) for e in edges]}
    if t in ("bfs","dfs"):
        s=r.randrange(n); x["start"]=s; y=walk(adj,s,t=="dfs")
        return pack(x,y,[y[:i+1] for i in range(len(y))] if tr else None)
    if t=="connected_components":
        unseen=set(range(n)); out=[]
        while unseen:
            comp=sorted(walk(adj,min(unseen))); unseen.difference_update(comp); out.append(comp)
        return pack(x,out)
    if t=="topological_sort":
        # random label permutation prevents trivial ascending labels
        perm=r.sample(range(n),n); edges=sorted((perm[u],perm[v]) for u,v in edges)
        adj=adjacency(n,edges,True); indeg=[0]*n
        for _,v in edges: indeg[v]+=1
        q=[i for i in range(n) if indeg[i]==0]; heapq.heapify(q); out=[]; trace=[]
        while q:
            u=heapq.heappop(q); out.append(u)
            for v in adj[u]:
                indeg[v]-=1
                if indeg[v]==0: heapq.heappush(q,v)
            if tr: trace.append(indeg[:])
        return pack({"n":n,"edges":[list(e) for e in edges]},out,trace if tr else None)
    # ensure connected graph for weighted tasks
    edges=sorted(set(edges)|{(i,i+1) for i in range(n-1)})
    weighted=[[u,v,r.randint(1,20)] for u,v in edges]; x["edges"]=weighted; trace=[]
    if t=="minimum_spanning_tree":
        parent=list(range(n))
        def find(u):
            while parent[u]!=u: u=parent[u]
            return u
        out=[]
        for u,v,w in sorted(weighted,key=lambda e:(e[2],e[0],e[1])):
            a,b=find(u),find(v)
            if a!=b: parent[a]=b; out.append([u,v,w])
            if tr: trace.append([u,v,w,a!=b])
        return pack(x,out,trace if tr else None)
    s=r.randrange(n); x["start"]=s; dist=[float("inf")]*n; dist[s]=0; q=[(0,s)]; adjw=[[] for _ in range(n)]
    for u,v,w in weighted: adjw[u].append((v,w)); adjw[v].append((u,w))
    while q:
        du,u=heapq.heappop(q)
        if du!=dist[u]: continue
        for v,w in adjw[u]:
            if du+w<dist[v]: dist[v]=du+w; heapq.heappush(q,(dist[v],v))
        if tr: trace.append([u,[None if v==float("inf") else v for v in dist]])
    return pack(x,dist,trace if tr else None)

@family("dynamic_programming","fibonacci knapsack coin_change matrix_chain_multiplication lis maximum_subarray",
        core=("knapsack","lis"),traces=("fibonacci","knapsack","coin_change","matrix_chain_multiplication","lis","maximum_subarray"))
def dp(t,r,d,tr):
    n=d.size
    if t=="fibonacci":
        n=r.randrange(n+1); a=[0,1]
        while len(a)<=n: a.append(a[-1]+a[-2])
        return pack(n,str(a[n]),[str(x) for x in a[:n+1]] if tr else None)
    if t=="knapsack":
        items=[[r.randint(1,10),r.randint(1,20)] for _ in range(n)]; cap=max(1,n*2); arr=[0]*(cap+1); trace=[]
        for w,v in items:
            for c in range(cap,w-1,-1): arr[c]=max(arr[c],arr[c-w]+v)
            if tr: trace.append(arr[:])
        return pack({"items":items,"capacity":cap},arr[-1],trace if tr else None)
    if t=="coin_change":
        coins=sorted(set(r.randint(1,12) for _ in range(min(n,10)))); amount=n*2; a=[0]+[amount+1]*amount
        for i in range(1,amount+1): a[i]=min([a[i-c]+1 for c in coins if c<=i]+[amount+1])
        return pack({"coins":coins,"amount":amount},a[-1] if a[-1]<=amount else -1,a if tr else None)
    if t=="matrix_chain_multiplication":
        n=min(n,64); dims=[r.randint(2,20) for _ in range(n+1)]; a=[[0]*n for _ in range(n)]
        for width in range(2,n+1):
            for i in range(n-width+1):
                j=i+width-1; a[i][j]=min(a[i][k]+a[k+1][j]+dims[i]*dims[k+1]*dims[j+1] for k in range(i,j))
        return pack(dims,a[0][-1],a if tr else None)
    a=values(r,n,d.vocab)
    if t=="lis":
        lengths=[]
        for i,x in enumerate(a): lengths.append(1+max([lengths[j] for j in range(i) if a[j]<x]+[0]))
        return pack(a,max(lengths),lengths if tr else None)
    a=[v-d.vocab//2 for v in a]; best=end=a[0]; steps=[end]
    for x in a[1:]: end=max(x,end+x); best=max(best,end); steps.append(end)
    return pack(a,best,steps if tr else None)

@family("combinatorial_optimization","tsp graph_coloring job_scheduling assignment_problem subset_sum sat",
        axes={t:("size",) for t in ("tsp","graph_coloring","job_scheduling","assignment_problem","subset_sum","sat")})
def optimization(t,r,d,tr):
    # Exact tiny instances, intentionally capped; output objective or feasibility.
    n=max(2,min(d.size,8))
    if t in ("tsp","assignment_problem"):
        mat=[[0 if t=="tsp" and i==j else r.randint(1,20) for j in range(n)] for i in range(n)]
        if t=="assignment_problem": y=min(sum(mat[i][j] for i,j in enumerate(p)) for p in permutations(range(n)))
        else: y=min(sum(mat[u][v] for u,v in zip((0,*p),(*p,0))) for p in permutations(range(1,n)))
        return pack(mat,y)
    if t=="graph_coloring":
        edges=random_graph(r,n)
        def valid(k):
            colors=[-1]*n; adj=adjacency(n,edges)
            def dfs(i):
                if i==n:return True
                for c in range(k):
                    if all(colors[j]!=c for j in adj[i]):
                        colors[i]=c
                        if dfs(i+1):return True
                        colors[i]=-1
                return False
            return dfs(0)
        return pack({"n":n,"edges":[list(e) for e in edges]},next(k for k in range(1,n+1) if valid(k)))
    if t=="job_scheduling":
        jobs=[[r.randint(0,n),r.randint(1,n)] for _ in range(n)]; jobs=[[s,s+duration] for s,duration in jobs]
        end=-1; count=0
        for s,e in sorted(jobs,key=lambda z:z[1]):
            if s>=end: end=e; count+=1
        return pack(jobs,count)
    if t=="subset_sum":
        a=values(r,n,d.vocab); q=r.randrange(sum(a)+2); reachable={0}
        for x in a: reachable|={s+x for s in reachable}
        return pack({"sequence":a,"sum":q},q in reachable)
    clauses=[[r.choice([-1,1])*r.randint(1,n) for _ in range(3)] for _ in range(n*3)]
    y=any(all(any(bits[abs(v)-1]==(v>0) for v in c) for c in clauses) for bits in product([False,True],repeat=n))
    return pack({"n":n,"clauses":clauses},y)

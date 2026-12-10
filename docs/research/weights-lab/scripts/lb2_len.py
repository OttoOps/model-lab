import json,sys,collections
d=json.load(open(sys.argv[1]))
print("n",len(d))
by=collections.defaultdict(list)
cjk=0
for x in d:
    c=x["context"]; n=len(c)
    if sum(1 for ch in c[:20000] if '一'<=ch<='鿿')>2000: cjk+=1
    by[x["length"]].append(n)
print("mostly-CJK contexts (first 20k chars >10% CJK):",cjk)
for k,v in by.items():
    v.sort(); 
    print(k,len(v),"chars min",v[0],"median",v[len(v)//2],"max",v[-1])
allc=sorted(len(x["context"]) for x in d)
for thr_tokens in (120000,131072,262144):
    for cpt in (3.5,4.0):
        print(f"est fits <= {thr_tokens} tok at {cpt} chars/tok:", sum(1 for n in allc if n/cpt <= thr_tokens-2000))

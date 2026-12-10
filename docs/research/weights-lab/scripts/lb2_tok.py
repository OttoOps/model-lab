import json,sys,collections
from tokenizers import Tokenizer
tok=Tokenizer.from_file(sys.argv[2])
d=json.load(open(sys.argv[1]))
rows=[]
B=16
for i in range(0,len(d),B):
    batch=d[i:i+B]
    enc=tok.encode_batch([x["context"] for x in batch], add_special_tokens=False)
    for x,e in zip(batch,enc):
        rows.append((x["length"], x["difficulty"], len(e.ids), len(x["context"])))
by=collections.defaultdict(list)
for l,dif,n,c in rows: by[l].append(n)
for k in ("short","medium","long"):
    v=sorted(by[k]); print(k,len(v),"tokens min",v[0],"median",v[len(v)//2],"max",v[-1])
allt=sorted(r[2] for r in rows)
print("chars/token overall", round(sum(r[3] for r in rows)/sum(r[2] for r in rows),2))
for thr in (120000,131072,250000,262144):
    n=sum(1 for t in allt if t<=thr)
    print(f"context <= {thr} tokens: {n}/503;", {k:sum(1 for t in by[k] if t<=thr) for k in ("short","medium","long")})

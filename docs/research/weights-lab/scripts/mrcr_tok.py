import json,sys,os,collections
import pyarrow.parquet as pq
import tiktoken
from tokenizers import Tokenizer
ddir, tokpath = sys.argv[1], sys.argv[2]
enc=tiktoken.get_encoding("o200k_base")
qt=Tokenizer.from_file(tokpath)
edges=[4096,8192,16384,32768,65536,131072,262144,524288,1048576]
def binof(n):
    if n<=edges[0]: return "<=4096"
    for lo,hi in zip(edges[:-1],edges[1:]):
        if lo< n <=hi or (lo==4096 and n==4096): return f"({lo},{hi}]"
    return ">1048576"
res=[]
for f in sorted(os.listdir(ddir)):
    if not f.endswith(".parquet"): continue
    t=pq.read_table(os.path.join(ddir,f),columns=["prompt","answer","n_needles","n_chars","total_messages","date_added"]).to_pylist()
    for r in t:
        msgs=json.loads(r["prompt"])
        contents=[m["content"] for m in msgs]
        o=sum(len(x) for x in enc.encode_ordinary_batch(contents, num_threads=16)) + len(enc.encode_ordinary(r["answer"]))
        b=binof(o)
        q=None
        if r["n_chars"]<=1_500_000:
            q=sum(len(e.ids) for e in qt.encode_batch(contents, add_special_tokens=False)) + 5*len(msgs)
            qa=len(qt.encode(r["answer"], add_special_tokens=False).ids)
        else:
            qa=None
        res.append((r["n_needles"],b,o,q,qa,r["date_added"]))
    print("done",f,file=sys.stderr,flush=True)
cnt=collections.Counter((n,b) for n,b,*_ in res)
order=["<=4096"]+[f"({lo},{hi}]" for lo,hi in zip(edges[:-1],edges[1:])]+[">1048576"]
for n in (2,4,8):
    print(n,"needles:",{b:cnt[(n,b)] for b in order if cnt[(n,b)]})
for n in (2,4,8):
    rows=[r for r in res if r[0]==n and r[1]=="(131072,262144]"]
    fit=[r for r in rows if r[3] is not None and r[3]+r[4]<=262144]
    qs=sorted(r[3] for r in rows if r[3] is not None)
    print(n,"needles bin (131072,262144]:",len(rows),"rows; Qwen4 est prompt tokens min",qs[0] if qs else None,"max",qs[-1] if qs else None,"; prompt+answer <=262144:",len(fit))
    below=[r for r in res if r[0]==n and r[3] is not None and r[3]+r[4]<=262144]
    print("   all rows with Qwen4 prompt+answer <= 262144:",len(below))

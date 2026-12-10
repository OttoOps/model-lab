import json, sys, glob, os
tot=0
for p in sorted(glob.glob(os.path.join(sys.argv[1], "BFCL_v4_*.json"))):
    if "format_sensitivity" in p:
        d=json.load(open(p)); print("format_sensitivity source ids:", {k:len(v) for k,v in d.items()}, "sum", sum(len(v) for v in d.values())); continue
    n=0; ids=[]
    with open(p) as f:
        for line in f:
            line=line.strip()
            if not line: continue
            o=json.loads(line); n+=1; ids.append(o.get("id"))
    tot+=n
    print(f"{os.path.basename(p):45s} {n:5d}  first={ids[0]} last={ids[-1]}")
print("total", tot)

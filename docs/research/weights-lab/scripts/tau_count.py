import json,sys,os
d=sys.argv[1]
for n in ["airline_tasks.json","retail_tasks.json","telecom_small.json"]:
    t=json.load(open(os.path.join(d,n)))
    print(n, type(t).__name__, len(t))
    if isinstance(t,list):
        rb={}
        for x in t:
            k=str((x.get("evaluation_criteria") or {}).get("reward_basis"))
            rb[k]=rb.get(k,0)+1
        print("  reward_basis:", rb)
for n in ["airline_split.json","retail_split.json","telecom_split.json"]:
    s=json.load(open(os.path.join(d,n)))
    print(n, {k:len(v) for k,v in s.items()})
m=json.load(open(os.path.join(d,"text_manifest.json")))
print(json.dumps(m)[:1500])

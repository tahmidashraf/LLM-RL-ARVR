import urllib.parse
import json, os, urllib.request, re, sys, time
API="https://huggingface.co/api/datasets/XraiLab/FAST-Dataset/tree/main/Tracking?recursive=true"
d=json.load(urllib.request.urlopen(API, timeout=120))
files=[e['path'] for e in d if e['type']=='file' and e['path'].endswith('.csv')
       and ('BuildA' in e['path'] or 'BuildB' in e['path'])]
files.sort()
out="data/fast/Tracking"
print("to download:", len(files), flush=True)
ok=0
for i,p in enumerate(files):
    name=os.path.basename(p)
    dst=os.path.join(out,name)
    if os.path.exists(dst) and os.path.getsize(dst)>100000:
        ok+=1; continue
    url="https://huggingface.co/datasets/XraiLab/FAST-Dataset/resolve/main/"+urllib.parse.quote(p)
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url,dst); ok+=1; break
        except Exception as e:
            time.sleep(3)
            if attempt==2: print("FAIL",name,e,flush=True)
    if (i+1)%20==0: print(f"{i+1}/{len(files)} ok={ok}",flush=True)
print("DONE ok=",ok,flush=True)

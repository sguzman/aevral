"""C037 M00: no target magnitudes or forecast scores parsed."""
import csv, pathlib, sys, hashlib, zipfile, collections, math, json, io
p=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def rows(f):return list(csv.DictReader(f))
def readzip(z,n):return rows(io.TextIOWrapper(z.open(n),encoding='utf-8',newline=''))
def restore(reg,filename,manifest,committed=None):
 r=rows(open(reg,newline=''));assert len(r)==1
 a=r[0];raw=(p/filename).read_bytes()
 assert len(raw)==int(a['zip_bytes']) and hashlib.sha256(raw).hexdigest()==a['sha256']
 z=zipfile.ZipFile(io.BytesIO(raw))
 m=z.read(manifest)
 if committed:assert m==pathlib.Path(committed).read_bytes()
 base=pathlib.PurePosixPath(manifest).parent
 for l in m.decode().splitlines():
  h,n=l.split();assert hashlib.sha256(z.read(str(base/n))).hexdigest()==h
 return z
def mi(s):return int(s[:4])*12+int(s[5:7])-1
def fmt(m):return f'{m//12:04d}-{m%12+1:02d}-01'
def write(name,header,values):
 with (out/name).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(values)
b=restore('results/C028/b01/artifact.csv','b00.zip','b00/EVIDENCE.sha256','results/C028/b00/derived.sha256')
t=restore('results/C036/m03/artifact.csv','tournament.zip','EVIDENCE.sha256','results/C036/m03/EVIDENCE.sha256')
co=rows(open('results/C027/s04/monthly-cohort.csv',newline=''))
lab=readzip(b,'b00/preassessment.csv')
key=lambda r:(r['target'],int(r['horizon']),r['origin_et_month'])
assert len(co)==3118 and len({key(r) for r in co})==3118
eligible={key(r):r for r in co if r['partition']!='assessment' and r['target_available_et_date']<='2021-01-01'}
assert len(lab)==len(eligible)==2428 and {key(r) for r in lab}==set(eligible)
groups=collections.defaultdict(list)
for r in lab:
 orig=r['origin_et_month'];h=int(r['horizon']);k=key(r)
 assert h in (1,3,6,12,24) and r['partition'] in ('train','development','gap')
 for name in ('origin_utc','reference_month','target_available_et_date','source_vintage','partition','development_fold'):
  assert r[name]==eligible[k][name],(k,name)
 assert mi(r['reference_month'])==mi(orig)+h-1 and mi(r['target_available_et_date'])>=mi(r['reference_month'])+1
 groups[k[:2]].append(r)
assert len(groups)==10
rank=readzip(t,'rankings.csv')
ids=collections.defaultdict(set)
for r in rank:
 k=r['target'],int(r['horizon']);v=r['family'],r['recipe']
 assert k in groups and v not in ids[k] and int(r['n'])==84
 ids[k].add(v)
assert len(rank)==1960 and all(len(s)==196 for s in ids.values())
assert len({frozenset(s) for s in ids.values()})==1
membership=[];support=[];training=[];calibration=[];calkeys=[]
regimes=['negative','low','high','missing']
folds=[('D1','2012-01-01',36),('D2','2015-01-01',24),('D3','2017-01-01',24)]
for (target,h),g in sorted(groups.items()):
 g=sorted(g,key=lambda r:r['origin_et_month']);dev=[r for r in g if r['partition']=='development'];assert len(dev)==84
 cnt=collections.Counter()
 for r in dev:
  o=r['origin_et_month'];f=r['development_fold'];y=o[:4]
  assert (f=='D1' and '2012'<=y<='2014') or (f=='D2' and '2015'<=y<='2016') or (f=='D3' and '2017'<=y<='2018')
  v=r['lag2'];x=float(v) if v else None
  assert x is None or math.isfinite(x)
  regime='missing' if x is None else 'negative' if x<0 else 'low' if x<.2 else 'high'
  membership.append((target,h,f,o,y,regime,v))
  for a,k in [('fold',f),('year',y),('regime',regime)]:cnt[a,k]+=1
 for a,ks in [('fold',[x[0] for x in folds]),('year',list(map(str,range(2012,2019)))),('regime',regimes)]:
  assert sum(cnt[a,k] for k in ks)==84
  for k in ks:
   n=cnt[a,k];support.append((target,h,a,k,n,int(n>=12)))
 for f,cut,nd in folds:
  assert cnt['fold',f]==nd
  c=mi(cut)
  def train(cutoff,w=None):
   return [r for r in g if r['partition']!='gap' and r['origin_et_month']<cutoff[:7] and r['target_available_et_date']<=cutoff and (w is None or mi(r['origin_et_month'])>=mi(cutoff)-w)]
  for w in [None,60,120]:
   tr=train(cut,w);training.append((target,h,f,cut,'expanding' if w is None else w,len(tr),int(len(tr)>=24)))
  union=set()
  for offset in [60,48,36,24,12]:
   ic=fmt(c-offset);end=fmt(c-offset+12)
   tr=train(ic);val=[r for r in g if r['partition']!='gap' and ic[:7]<=r['origin_et_month']<end[:7] and r['target_available_et_date']<=cut]
   assert not {key(r) for r in tr}&{key(r) for r in val}
   assert all(r['origin_et_month']<cut[:7] for r in val)
   ok=len(tr)>=24
   for r in val:
    if ok:
     k=key(r);assert k not in union;union.add(k);calkeys.append((target,h,f,ic,r['origin_et_month'],r['target_available_et_date']))
   calibration.append((target,h,f,cut,ic,end,len(tr),len(val),int(ok)))
  training.append((target,h,f,cut,'calibration_union',len(union),int(len(union)>=24)))
assert len(membership)==840 and len(support)==140 and len(training)==120 and len(calibration)==150
write('slice-membership.csv',['target','horizon','fold','origin','year','regime','lag2_pp'],membership)
write('slice-support.csv',['target','horizon','slice_type','slice','n','inference_eligible'],support)
write('training-support.csv',['target','horizon','fold','cutoff','window','n','eligible'],training)
write('calibration-support.csv',['target','horizon','fold','outer_cutoff','inner_cutoff','inner_end','n_train','n_calibration','train_eligible'],calibration)
write('calibration-keys.csv',['target','horizon','fold','inner_cutoff','origin','available'],calkeys)
summary={'cohort_keys':len(co),'preassessment_keys':len(lab),'development_keys':len(membership),'recipe_task_keys':len(rank),'distinct_recipes':196,'slice_support_rows':len(support),'training_support_rows':len(training),'inner_calibration_groups':len(calibration),'calibration_key_rows':len(calkeys),'fits':0,'actual_values_parsed':False,'scores_parsed':False}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('PASS',json.dumps(summary,sort_keys=True))

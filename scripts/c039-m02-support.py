import csv,sys,pathlib,collections
p=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
with p.open(newline='') as f:
 reader=csv.DictReader(f);keys=[{k:r[k] for k in ['target','horizon','origin_et_month','target_available_et_date','partition']} for r in reader]
assert len(keys)==2428 and len({(r['target'],r['horizon'],r['origin_et_month']) for r in keys})==2428
assert all(r['partition'] in ('train','development','gap') and r['origin_et_month']<'2021-01' and r['target_available_et_date']<='2021-01-01' for r in keys)
groups=collections.defaultdict(list)
for r in keys:groups[r['target'],int(r['horizon'])].append(r)
assert len(groups)==10
rows=[];roster=[];summary=[]
for (t,h),g in sorted(groups.items()):
 seen=set();empty=0
 for y in range(2016,2021):
  cut=f'{y}-01-01';end=f'{y+1}-01-01'
  tr=[r for r in g if r['origin_et_month']<cut[:7] and r['target_available_et_date']<=cut]
  ev=[r for r in g if cut[:7]<=r['origin_et_month']<end[:7] and r['target_available_et_date']<='2021-01-01']
  if not ev:empty+=1;continue
  assert len(tr)>=24
  rows.append([t,h,'FINAL','inner','2021-01-01',cut,end,len(tr),len(ev)])
  for r in sorted(ev,key=lambda r:r['origin_et_month']):
   assert r['origin_et_month'] not in seen;seen.add(r['origin_et_month'])
   roster.append([t,h,cut,r['origin_et_month'],r['target_available_et_date'],r['partition']])
 summary.append([t,h,5-empty,empty,len(seen)])
 assert len(seen)>=24
assert len(rows)<=50
for name,header,data in [('grid.csv',['target','horizon','fold','stage','outer_cutoff','cutoff','end','n_train','n_eval'],rows),('calibration-keys.csv',['target','horizon','inner_cutoff','origin','available','partition'],roster),('summary.csv',['target','horizon','inner_groups','empty_blocks','n_calibration'],summary)]:
 with (out/name).open('w',newline='') as f:w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(data)
print('PASS',len(rows),len(roster),len(summary),'zero fits, zero assessment outcomes')

"""C046 M02: independently published hourly archive cross-check, fingerprints only."""
import csv,datetime as dt,decimal,hashlib,io,pathlib,sys,time,urllib.request,zipfile
from decimal import Decimal as D
decimal.getcontext().prec=60
out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
def read(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def stamp(d):return int(dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp())
def canon(x):
 return (format(x.normalize(),'f') if x else '0') if isinstance(x,D) else str(x)
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
opener=urllib.request.build_opener(NoRedirect);last=None;requests=0
def fetch(url,cap):
 global last,requests
 if last is not None:time.sleep(max(0,1-(time.monotonic()-last)))
 last=time.monotonic();requests+=1;assert requests<=12
 with opener.open(urllib.request.Request(url,headers={'User-Agent':'Aevral-public-research/0.1'}),timeout=15) as f:
  assert f.status==200
  b=f.read(cap+1);assert len(b)<=cap;return b
source=[r for r in read('results/C046/m00/receipts.csv') if r['interval']=='1h']
parents={(r['symbol'],r['month']):r for r in read('results/C046/m01r/receipts.csv')}
assert len(source)==6 and len(parents)==166
passed=matched=hours=0
with (out/'comparison.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['symbol','month','source_sha256','official_hourly_sha256','reconstructed_hourly_sha256','hours','status','error'])
 for r in source:
  sym,m=r['symbol'],r['month'];p=parents[sym,m];h=official='';n=0
  try:
   assert r['status']=='passed' and p['status']=='reused_complete'
   name=f'{sym}-1h-{m}';url=r['url']
   check=fetch(url+'.CHECKSUM',1024).decode('ascii').split()
   assert len(check)==2 and check[0].lower()==r['observed_sha256'] and check[1].lstrip('*')==name+'.zip'
   b=fetch(url,2*1024*1024);h=hashlib.sha256(b).hexdigest()
   assert h==r['observed_sha256'] and len(b)==int(r['zip_bytes'])
   with zipfile.ZipFile(io.BytesIO(b)) as z:
    ms=z.infolist();assert len(ms)==1 and ms[0].filename==name+'.csv' and ms[0].file_size<=8*1024*1024
    data=z.read(ms[0]);assert len(data)==int(r['csv_bytes'])
   unit=1000000 if m>='2025-01' else 1000
   start=stamp(m+'-01');d=dt.date.fromisoformat(m+'-01');end=stamp(str(d.replace(year=d.year+1,month=1) if d.month==12 else d.replace(month=d.month+1)))
   dig=hashlib.sha256()
   for x in csv.reader(io.StringIO(data.decode('ascii'))):
    assert len(x)==12
    t=start+n*3600;assert int(x[0])==t*unit and int(x[6])==(t+3600)*unit-1
    op,hi,lo,c,v,q,tb,tq=map(D,[x[1],x[2],x[3],x[4],x[5],x[7],x[9],x[10]])
    trades=int(x[8]);assert all(y.is_finite() for y in (op,hi,lo,c,v,q,tb,tq))
    assert 0<lo<=min(op,c)<=max(op,c)<=hi and 0<=tb<=v and 0<=tq<=q and trades>=0
    dig.update((','.join(map(canon,(t,op,hi,lo,c,v,q,trades,tb,tq)))+'\n').encode('ascii'));n+=1
   assert n==(end-start)//3600==int(p['complete_hours'])==int(r['rows'])
   official=dig.hexdigest();passed+=1;hours+=n
   same=official==p['hourly_sha256'];matched+=same
   status='matched' if same else 'fingerprint_mismatch';err=''
  except Exception as e:status='failed';err=f'{type(e).__name__}: {e}'[:300]
  w.writerow([sym,m,h,official,p['hourly_sha256'],n,status,err]);f.flush()
assert requests<=12
(out/'gate.log').write_text(f'{"PASS" if passed==matched==6 else "FAIL"} {passed} {matched} {hours} {requests} zero fits\n')
print((out/'gate.log').read_text().strip())

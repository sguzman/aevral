"""C034 M00: three bounded requests to published static research downloads. No scraping, no retry."""
import datetime as dt,hashlib,io,json,pathlib,sys,time,urllib.error,urllib.parse,urllib.request,zipfile
out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
spec=[
 ("appendix","GET","https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/fred-md_appendix0324.zip?hash=C8B84CF979313F21D9034FE68134E8EF&sc_lang=en"),
 ("historical_1999_2014","HEAD","https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/historical_fred-md.zip?hash=8A23C5FAF7A0D743A353D77DF4704028&sc_lang=en"),
 ("historical_2015_2025","HEAD","https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/historical-vintages-of-fred-md-2015-01-to-2025-12.zip")]
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
opener=urllib.request.build_opener(NoRedirect)
now=lambda:dt.datetime.now(dt.timezone.utc).isoformat()
rows=[];blocked=False;used=0;total=0
for ident,method,url in spec:
 rec=dict(id=ident,method=method,url=url,status="skipped_host_blocked" if blocked else "pending")
 if not blocked:
  if used:time.sleep(3)
  p=urllib.parse.urlsplit(url);assert p.scheme=="https" and p.hostname=="www.stlouisfed.org" and not p.username and not p.password
  used+=1;rec["requested_utc"]=now();data=bytearray()
  try:
   req=urllib.request.Request(url,method=method,headers={"User-Agent":"Aevral noncommercial research archive feasibility probe","Accept-Encoding":"identity"})
   try:resp=opener.open(req,timeout=45)
   except urllib.error.HTTPError as e:resp=e
   with resp:
    rec.update(http_status=resp.code,content_type=resp.headers.get("Content-Type"),content_length=resp.headers.get("Content-Length"),location=resp.headers.get("Location"),response_date=resp.headers.get("Date"))
    if resp.code!=200:rec["status"]="http_"+str(resp.code);blocked=True
    elif method=="HEAD":rec["status"]="head_ok"
    else:
     cap=8*1024*1024-total
     while len(data)<cap:
      chunk=resp.read(min(65536,cap-len(data)))
      if not chunk:break
      data.extend(chunk);total+=len(chunk)
     if len(data)==cap:rec["status"]="body_cap_reached";blocked=True
     else:
      assert data[:2]==b"PK"
      with zipfile.ZipFile(io.BytesIO(data)) as z:
       info=z.infolist();assert len(info)<=200 and sum(x.file_size for x in info)<=64*1024*1024
       assert len(set(z.namelist()))==len(info) and z.testzip() is None
       rec["members"]=[dict(name=x.filename,bytes=x.file_size) for x in info]
      rec["status"]="appendix_zip_valid"
  except Exception as e:rec.update(status="probe_failure",error=f"{type(e).__name__}: {e}");blocked=True
  rec.update(body_bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),completed_utc=now())
 rows.append(rec);print(ident,rec["status"],flush=True)
 (out/"probe.json").write_text(json.dumps(dict(requests=used,body_bytes=total,sources=rows),indent=2)+"\n")
assert used<=3 and total<=8*1024*1024
print("PROBE_COMPLETE",used,total)

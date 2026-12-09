"""Exact vintage/release reconciliation. No model fitting or network."""
import csv,hashlib,json,math,pathlib,posixpath,re,sys,xml.etree.ElementTree as E,zipfile
from collections import Counter
from datetime import date
from decimal import Decimal,localcontext
N="{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R="{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
P="{http://schemas.openxmlformats.org/package/2006/relationships}"
def colnum(ref):
    letters=re.fullmatch(r"([A-Z]+)[0-9]+",ref).group(1);n=0
    for c in letters:n=n*26+ord(c)-64
    return n
def read_book(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        strings=[]
        if "xl/sharedStrings.xml" in z.namelist():
            for si in E.fromstring(z.read("xl/sharedStrings.xml")):
                strings.append("".join(t.text or "" for t in si.iter(N+"t")))
        rel={r.attrib["Id"]:r.attrib["Target"] for r in E.fromstring(z.read("xl/_rels/workbook.xml.rels")).findall(P+"Relationship")}
        wb=E.fromstring(z.read("xl/workbook.xml"))
        for sheet in wb.find(N+"sheets"):
            target=rel[sheet.attrib[R+"id"]]
            dest=target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl",target))
            root=E.fromstring(z.read(dest))
            data=[];types={};formulas=0;errors=[]
            for row in root.find(N+"sheetData"):
                cells={}
                for c in row.findall(N+"c"):
                    ref=c.attrib["r"];idx=colnum(ref);kind=c.attrib.get("t","n");v=c.find(N+"v");value=None if v is None else v.text
                    types[kind]=types.get(kind,0)+1
                    if c.find(N+"f") is not None:formulas+=1
                    if kind=="s" and value is not None:value=strings[int(value)]
                    elif kind=="inlineStr":value="".join(t.text or "" for t in c.iter(N+"t"))
                    elif kind=="e":errors.append([ref,value])
                    if value is not None and value!="":cells[idx]=value
                if cells:data.append((int(row.attrib["r"]),cells))
            yield sheet.attrib["name"],data,types,formulas,errors
def month(s):
    if not s:return None
    m=re.fullmatch(r"(\d{4})[:/-](\d{1,2})(?:/\d{1,2})?",s.strip())
    if m and 1<=int(m[2])<=12:return f"{int(m[1]):04d}-{int(m[2]):02d}"
    m=re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})",s.strip())
    if m and 1<=int(m[1])<=12:return f"{int(m[3]):04d}-{int(m[1]):02d}"
    return None

def monthint(s):
    y,m=map(int,s.replace(":", "-").split("-"));assert 1<=m<=12;return 12*y+m-1
def fmt(i):return f"{i//12:04d}-{i%12+1:02d}"
def num(x):
    if x is None or x.strip() in ("","#N/A","NA"):return None
    v=Decimal(x);assert v.is_finite();return v
base=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
receipts={r["id"]:r for r in json.loads((base/"receipts.json").read_text())}
assert len(receipts)==6
for r in receipts.values():
    b=(base/r["file"]).read_bytes();assert len(b)==r["body_bytes"] and hashlib.sha256(b).hexdigest()==r["sha256"]
def book(id):return {name:data for name,data,types,formulas,errors in read_book(base/receipts[id]["file"]) if not formulas and not errors}
def growth(a,b):
    with localcontext() as ctx:
        ctx.prec=40
        return (a/b-1)*100,((a/b)**12-1)*100
stats=[];labels=[];exceptions=[];coverage=[];panel=[]
for series in ("pcpi","pcpix"):
    v=book(series+"_vintages")[series]
    header=v[0][1];assert header[1]=="DATE" and len(header)==338
    vintage={}
    for col,name in header.items():
        if col==1:continue
        m=re.fullmatch(series.upper()+r"(\d{2})M(\d{1,2})",name);assert m,name
        yy=int(m[1]);year=1900+yy if yy>=98 else 2000+yy
        vintage[col]=monthint(f"{year}-{m[2]}")
    assert list(vintage.values())==list(range(monthint("1998-11"),monthint("2026-11")+1))
    idx={}
    for _,row in v[1:]:
        t=monthint(row[1]);assert t not in idx
        idx[t]={c:num(row.get(c)) for c in vintage}
        for c,x in idx[t].items():
            if x is not None:
                assert x>0 and t<vintage[c],(series,fmt(t),fmt(vintage[c]),x)
                panel.append((series.upper(),fmt(t),fmt(vintage[c]),fmt(vintage[c]+1)+"-01",str(x)))
    assert list(idx)==list(range(monthint("1947-01"),monthint("2026-10")+1))
    for c,vm in vintage.items():
        nonmissing=[t for t,x in idx.items() if x[c] is not None]
        coverage.append((series.upper(),fmt(vm),len(nonmissing),fmt(min(nonmissing)) if nonmissing else "",fmt(max(nonmissing)) if nonmissing else ""))
    release=book(series+"_releases")["DATA"]
    assert dict(release)[5]=={1:"Date",2:"First",3:"Second",4:"Third",5:"Most_Recent"}
    counts=Counter();maxdiff=Decimal(0);release_months=[]
    for n,row in release:
        if n<=5:continue
        t=monthint(row[1]);release_months.append(t)
        first,second,third,recent=(num(row.get(c)) for c in (2,3,4,5))
        assert second is None and third is None
        # Earliest vintage containing the current month's level, not earliest
        # convenient pair after a revision. For pre-vintage backfill, never label first.
        candidates=[(vm,c) for c,vm in vintage.items() if idx[t][c] is not None]
        earliest=min(candidates) if candidates else None
        status="";mom=None;annual=None;vm=None;diff=None
        if first is None:
            status="missing_published_first"
        elif not earliest:
            status="no_index_vintage"
        else:
            vm,c=earliest
            if vm!=t+1:
                status="nonstandard_first_vintage"
            elif idx.get(t-1,{}).get(c) is None:
                status="missing_previous_same_vintage"
            else:
                mom,annual=growth(idx[t][c],idx[t-1][c])
                diff=abs(annual-first);maxdiff=max(maxdiff,diff)
                # Release workbook displayed to four decimals. One half unit
                # of rounding plus tiny numerical margin; no relaxed matching.
                status="matched" if diff<=Decimal("0.00005001") else "growth_mismatch"
        counts[status]+=1
        if status!="matched":
            exceptions.append((series.upper(),fmt(t),status,str(first) if first is not None else "",fmt(vm) if vm is not None else "",str(annual) if annual is not None else "",str(diff) if diff is not None else ""))
        # Only exact matched records are eligible; excluded values kept separately.
        labels.append((series.upper()+"_SA_FIRST_VINTAGE_MOM",fmt(t),status,fmt(vm) if vm is not None else "",fmt(vm+1)+"-01" if vm is not None else "",str(first) if first is not None else "",str(mom) if status=="matched" else "",str(annual) if status=="matched" else "",str(recent) if recent is not None else ""))
    assert release_months==sorted(set(release_months))
    stats.append({"series":series.upper(),"vintages":len(vintage),"index_months":len(idx),"release_rows":len(release_months),"first_release_period":fmt(min(release_months)),"last_release_period":fmt(max(release_months)),"status":dict(counts),"max_annualized_difference":str(maxdiff)})
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
write("candidate-targets.csv",["target","reference_month","status","vintage_month","conservative_available_et_date","published_first_annualized_pp","index_derived_mom_pp","index_derived_annualized_pp","published_recent_annualized_pp"],labels)
write("exceptions.csv",["series","reference_month","status","published_first_annualized_pp","first_index_vintage","computed_annualized_pp","absolute_difference_pp"],exceptions)
write("vintage-coverage.csv",["series","vintage_month","nonmissing_levels","first_reference_month","last_reference_month"],coverage)
write("vintage-panel.csv",["series","reference_month","vintage_month","conservative_available_et_date","index_level"],panel)
(out/"reconciliation.json").write_text(json.dumps({"series":stats,"panel_nonmissing_cells":len(panel),"candidate_rows":len(labels),"exception_rows":len(exceptions)},indent=2)+"\n")
print(json.dumps(stats))
print("RECONCILIATION_COMPLETE; no scores; unmatched targets excluded")

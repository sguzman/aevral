"""Offline macro panel audit and conservative vintage normalization."""
import csv,hashlib,json,math,pathlib,posixpath,re,sys,xml.etree.ElementTree as E,zipfile
from collections import Counter
from decimal import Decimal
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

base=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
receipts=json.loads((base/"receipts.json").read_text());summary=json.loads((base/"summary.json").read_text())
assert len(receipts)==summary["requests"]==40
assert sum(r["body_bytes"] for r in receipts)==summary["recorded_body_bytes"]==3923242
assert all(r["http_status"]==200 and r["outcome"]=="received" for r in receipts)
for r in receipts:
    b=(base/r["file"]).read_bytes();assert len(b)==r["body_bytes"] and hashlib.sha256(b).hexdigest()==r["sha256"]
def mi(s):
    y,m=map(int,s.replace(":", "-").split("-"));assert 1<=m<=12;return 12*y+m-1
def fmt(i):return f"{i//12:04d}-{i%12+1:02d}"
def reference(s):
    m=re.fullmatch(r"(\d{4}):Q([1-4])",s,re.I)
    assert m, f"unexpected quarterly observation label {s!r}"
    return int(m[1])*12+3*int(m[2])-1
def parse_header(s,name,freq):
    m=re.fullmatch(re.escape(name)+r"(\d{2}|\d{4})"+freq+r"(\d{1,2})",s,re.I)
    if not m:raise ValueError(f"unrecognized vintage header {s!r}")
    yy=int(m[1]);y=(1900+yy if yy>=60 else 2000+yy) if len(m[1])==2 else yy
    k=int(m[2]);assert 1<=k<=(12 if freq=="M" else 4)
    # quarter label deliberately treated as quarter end, not mid-quarter release.
    return y*12+(k-1 if freq=="M" else 3*k-1)
stats=[];cov=[];availability=[];total=0;exceptions=[]
with (out/"macro-vintage-panel.csv").open("w",newline="") as pf:
    w=csv.writer(pf);w.writerow(["series","reference_month","observation_frequency","vintage_label","vintage_frequency","conservative_available_et_date","level"])
    for x in summary["series"]:
        name=x["series"]
        if x["status"]!="usable":continue
        r=next(r for r in receipts if r["id"]==name+"_workbook")
        books=list(read_book(base/r["file"]));assert len(books)==1
        sheet,data,types,formulas,errors=books[0]
        header=data[0][1];freq="Q" if ":Q" in x["selected_label"] else "M"
        obs="M" if name in {"TRBASA","NBRBASA","NBRECBASA","BASEBASA"} else "Q"
        report={"series":name,"group":x["group"],"sheet":sheet,"frequency":freq,"rows":len(data),"first_headers":list(header.values())[:6],"last_headers":list(header.values())[-6:],"formulas":formulas,"excel_errors":len(errors),"unit_context":x["page_context"].split("27 Nov ’26")[-1].split("Documentation")[0][:700]}
        try:
            assert header[1].upper()=="DATE" and not formulas and all(v=="#N/A" for _,v in errors) and freq=="Q"
            cols={c:parse_header(v,name,freq) for c,v in header.items() if c!=1}
            assert list(cols.values())==sorted(set(cols.values()))
            rows={(mi(row[1]) if obs=="M" else reference(row[1])):row for _,row in data[1:]}
            assert len(rows)==len(data)-1 and list(rows)==sorted(rows)
            counts=Counter();bycol={c:[] for c in cols};tmp=[]
            for t,row in rows.items():
                for c,vm in cols.items():
                    val=row.get(c,"").strip()
                    if val in ("","#N/A","NA"):continue
                    v=Decimal(val);assert v.is_finite()
                    # A reference month at or after the conservative availability date is unusable.
                    if t>vm:
                        counts["future_reference_excluded"]+=1;continue
                    tmp.append((name,fmt(t),obs,header[c],freq,fmt(vm+1)+"-01",str(v)))
                    bycol[c].append(t)
                    counts["nonmissing"]+=1
                    if v<=0:counts["nonpositive"]+=1
                    if v<0:counts["negative"]+=1
                    if v==0:counts["zero"]+=1
            for c,vm in cols.items():
                known=bycol[c];cov.append((name,header[c],freq,fmt(vm+1)+"-01",len(known),fmt(min(known)) if known else "",fmt(max(known)) if known else ""))
            for o in range(mi("1998-12"),mi("2026-12")+1):
                eligible=[c for c,vm in cols.items() if vm<o]
                c=eligible[-1] if eligible else None
                known=bycol[c] if c is not None else []
                availability.append((name,fmt(o)+"-01",header[c] if c is not None else "",len(known),fmt(max(known)) if known else "",o-max(known) if known else ""))
            w.writerows(tmp);total+=counts["nonmissing"]
            report.update(status="accepted",observation_frequency=obs,vintages=len(cols),first_vintage=header[next(iter(cols))],last_vintage=header[next(reversed(cols))],reference_rows=len(rows),counts=dict(counts))
        except (ValueError,AssertionError,KeyError,ArithmeticError) as e:
            report.update(status="schema_unverified",error=str(e));exceptions.append(name)
        stats.append(report);print(name,report["status"],report.get("counts",{}),flush=True)
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
write("vintage-coverage.csv",["series","vintage_label","frequency","available_et_date","nonmissing_levels","first_reference","last_reference"],cov)
write("origin-availability.csv",["series","origin_et_date","latest_eligible_vintage","nonmissing_levels","latest_reference","age_months"],availability)
(out/"audit.json").write_text(json.dumps({"series":stats,"accepted":8-len(exceptions),"excluded":exceptions,"nonmissing_cells":total},indent=2)+"\n")
print(f"AUDIT_COMPLETE accepted={8-len(exceptions)}/8 normalized_cells={total}; zero fits")

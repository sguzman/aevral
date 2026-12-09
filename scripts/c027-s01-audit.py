"""Offline CPI workbook audit: verify receipts, exact cell encodings, headers and coverage.
No fit, no network. Do not infer release dates or silently map unknown columns.
"""
import csv,hashlib,json,pathlib,posixpath,re,sys,xml.etree.ElementTree as E,zipfile
base=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
receipts=json.loads((base/"receipts.json").read_text())
summary=json.loads((base/"summary.json").read_text())
assert len(receipts)==summary["requests"]==6
assert sum(r["body_bytes"] for r in receipts)==summary["recorded_body_bytes"]==2013684
assert all(r["http_status"]==200 and r["outcome"]=="usable" for r in receipts)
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
report=[]
for r in receipts:
    path=base/r["file"];b=path.read_bytes()
    assert len(b)==r["body_bytes"] and hashlib.sha256(b).hexdigest()==r["sha256"]
    if not r["id"].endswith(("vintages","releases")):
        assert b.startswith(b"%PDF-");continue
    for name,data,types,formulas,errors in read_book(path):
        assert data
        record={"id":r["id"],"sheet":name,"nonempty_rows":len(data),"max_column":max(max(c) for _,c in data),"cell_types":types,"formulas":formulas,"errors_count":len(errors),"errors_sample":errors[:12]}
        # Bounded structural samples, retaining literal workbook strings.
        def sample(row,full=False):
            no,c=row;keys=sorted(c)
            if not full and len(keys)>14:keys=keys[:8]+keys[-6:]
            return {"row":no,"cells":{str(k):c[k] for k in keys}}
        record["first_rows"]=[sample(x,name=="NOTES") for x in data[:12]]
        record["last_rows"]=[sample(x) for x in data[-8:]]
        record["header_candidates"]=[sample(x,True) for x in data[:5] if len(x[1])>10]
        record["disruption_rows"]=[sample(x) for x in data if month(x[1].get(1)) in {"2025-09","2025-10","2025-11","2025-12"}]
        report.append(record)
        print(r["id"],name,"rows",len(data),"cols",record["max_column"],"formulas",formulas,"errors",len(errors),flush=True)
assert len(report)==6
(out/"workbook-audit.json").write_text(json.dumps(report,indent=2)+"\n")
print("PASS 6 receipts; 4 workbooks; 6 sheets; 2 methodology PDFs; exact raw hashes verified; target extraction not yet certified")

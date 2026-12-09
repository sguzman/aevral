"""S03 offline benchmark schema audit, no scores or requests."""
import csv,hashlib,json,pathlib,posixpath,re,sys,xml.etree.ElementTree as E,zipfile
from html.parser import HTMLParser
from urllib.parse import urljoin,urlsplit
from collections import Counter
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

base=pathlib.Path(sys.argv[1]);cleveland=pathlib.Path(sys.argv[2]);out=pathlib.Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
r=json.loads((base/"receipts.json").read_text())
assert len(r)==4 and sum(x["body_bytes"] for x in r)==79247
assert all(x["http_status"]==200 and x["outcome"]=="received" for x in r)
report=[]
for x in r:
    p=base/x["file"];b=p.read_bytes()
    assert len(b)==x["body_bytes"] and hashlib.sha256(b).hexdigest()==x["sha256"]
    if x["kind"]!="xlsx":continue
    for name,data,types,formulas,errors in read_book(p):
        assert name=="Median_Level" and not formulas and not errors
        header=data[0][1];counts=Counter()
        for _,row in data[1:]:
            for c in header:
                v=row.get(c,"").strip()
                counts[(c,"missing" if v in ("","#N/A","NA","N/A") else "present")]+=1
        report.append({"id":x["id"],"sheet":name,"rows":len(data),"header":header,"first_rows":data[:8],"last_rows":data[-4:],"counts":[[c,status,n] for (c,status),n in sorted(counts.items())],"formulas":formulas,"errors":len(errors)})
assert len(report)==2
class Links(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.href=None;self.parts=[];self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=="a":self.href=dict(attrs).get("href");self.parts=[]
    def handle_data(self,s):
        if self.href:self.parts.append(s)
    def handle_endtag(self,tag):
        if tag=="a" and self.href:self.links.append((self.href," ".join(" ".join(self.parts).split())));self.href=None
p=Links();p.feed((cleveland/"raw/cleveland_nowcast-4.body").read_text(errors="replace"))
url="https://www.clevelandfed.org/our-research/indicators-and-data/inflation-nowcasting"
links=sorted(set((label,urljoin(url,href)) for href,label in p.links if urlsplit(urljoin(url,href)).path.lower().endswith((".csv",".xlsx",".xls",".zip",".json"))))
(out/"benchmark-audit.json").write_text(json.dumps({"spf":report,"cleveland_explicit_data_download_links":links,"limitation":"Only explicit hyperlink downloads from archived HTML inspected; dynamic chart data availability not established."},indent=2)+"\n")
print("PASS SPF 4 response hashes; two median workbooks inspected; Cleveland explicit file links",len(links),"; no scores")

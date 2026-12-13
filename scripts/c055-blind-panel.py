"""C055 outcome isolation: byte-preserving train/features, zeroed dev labels."""
import hashlib,pathlib,sys,tempfile

PIN="3d794397ec5692bbdfd75a26dd79cf69bc38c592270f7cd9ebeb07c02bb13f5f"
HEADER=("symbol,partition,horizon_hours,origin_epoch,hour_utc,weekday_utc"+ "".join(
    f",past_{v}_{h}" for h in (1,6,24,168) for v in ("return","rv","quote","trades"))+
    ",future_return,future_rv,future_quote,future_trades").encode("ascii")+b"\n"

def fields(raw):
    assert raw.endswith(b"\n") and b"\r" not in raw
    row=raw[:-1].split(b",")
    assert len(row)==26 and row[1] in (b"train",b"development")
    return row

def blind(raw):
    row=fields(raw)
    if row[1]==b"train":return raw
    return b",".join(row[:22]+[b"0"]*4)+b"\n"

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def mask(source,destination):
    with source.open("rb") as f,destination.open("xb") as out:
        assert f.readline()==HEADER
        out.write(HEADER)
        for raw in f:out.write(blind(raw))
    return verify(source,destination)

def verify(source,destination):
    counts={b"train":0,b"development":0}
    with source.open("rb") as f,destination.open("rb") as g:
        assert f.readline()==g.readline()==HEADER
        for a in f:
            b=g.readline()
            x,y=fields(a),fields(b)
            assert x[:22]==y[:22]
            if x[1]==b"train":assert a==b
            else:assert y[22:]==[b"0"]*4
            counts[x[1]]+=1
        assert g.read(1)==b""
    return counts

def selftest():
    with tempfile.TemporaryDirectory() as td:
        p=pathlib.Path(td);a=p/"natural.csv";b=p/"blind.csv"
        train=b",".join([b"BTCUSDT",b"train"]+[b"1"]*24)+b"\n"
        dev=b",".join([b"BTCUSDT",b"development"]+[b"2"]*20+[b"bad"]*4)+b"\n"
        a.write_bytes(HEADER+train+dev)
        assert mask(a,b)=={b"train":1,b"development":1}
        assert b.read_bytes()==HEADER+train+b",".join(fields(dev)[:22]+[b"0"]*4)+b"\n"
        b.write_bytes(HEADER+train+dev)
        try:verify(a,b)
        except AssertionError:pass
        else:raise AssertionError("unmasked labels accepted")
    print("PASS_C055_BLIND_SYNTHETIC")

def main():
    a,b,out=map(pathlib.Path,sys.argv[1:])
    assert a.resolve()!=b.resolve() and sha(a)==PIN
    counts=mask(a,b)
    assert counts=={b"train":252654,b"development":69874}
    assert sha(a)==PIN
    out.mkdir(parents=True,exist_ok=True)
    (out/"fingerprints.csv").write_text(f"artifact,sha256\nnatural.csv,{PIN}\nblind.csv,{sha(b)}\n",encoding="ascii")
    print("PASS_C055_BLIND 252654 69874 zero assessment")

if __name__=="__main__":
    if sys.argv[1:]==["--selftest"]:selftest()
    else:main()

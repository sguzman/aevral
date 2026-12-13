"""Independent C055 train-only NumPy architecture replay (all detailed arrays scratch)."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
import csv,datetime as dt,hashlib,math,pathlib,sys
from collections import defaultdict
from contextlib import ExitStack
import numpy as np

SYMS=("BTCUSDT","ETHUSDT")
HS=(1,6,24,168)
HEADS=("rv","quote","trades")
REC=("prior_reference","joint_ridge","random_feature_ridge","single_mlp","joint_mlp")
TRAIN=(32289,32214,31944,29880)
DEV=1704067200
END=1735689600
EPS=1e-12
HEADER=["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]+[f"past_{v}_{h}" for h in HS for v in ("return","rv","quote","trades")]+["future_return","future_rv","future_quote","future_trades"]
FIELDS={
 "forecasts.csv":"symbol,horizon_hours,target,origin_epoch,recipe,normalized_prediction,prediction",
 "scaling.csv":"horizon_hours,kind,index,mean,sd",
 "calibration.csv":"horizon_hours,head_index,bucket,train_n,offset",
 "parameters.csv":"horizon_hours,model,head_index,parameter_index,value",
 "epochs.csv":"horizon_hours,model,head_index,epoch,steps,train_objective",
 "permutations.csv":"horizon_hours,epoch,train_n,sha256",
 "diagnostics.csv":"horizon_hours,model,head_index,train_n,dimension,normal_residual",
}
MASK=(1<<64)-1

def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def finite(x):
    v=float(x);assert math.isfinite(v);return v

def nonneg(x):
    v=finite(x);assert v>=0;return v

def count(x):
    v=int(x);assert 0<=v<2**64;return v

def reader(f,header):
    r=csv.reader(f);assert next(r)==header;return r

def decode(row,train):
    assert len(row)==26
    o=int(row[3]);date=dt.datetime.fromtimestamp(o,dt.timezone.utc)
    assert (int(row[4]),int(row[5]))==(date.hour,date.weekday())
    x=[]
    for j in range(6,22,4):
        r=finite(row[j]);v=max(nonneg(row[j+1]),EPS)
        x.extend((r,math.log(v),math.log1p(nonneg(row[j+2])),math.log1p(count(row[j+3])),r/math.sqrt(v)))
    y=None
    if train:
        y=[math.log(max(nonneg(row[23]),EPS)),math.log1p(nonneg(row[24])),math.log1p(count(row[25]))]
    assert all(map(math.isfinite,x))
    return o,date.weekday()*24+date.hour,x,y

def load(path):
    data={}
    with path.open(encoding="ascii",newline="") as f:
        rr=reader(f,HEADER)
        for sym in SYMS:
            for part in ("train","development"):
                train=part=="train"
                for h,ntrain in zip(HS,TRAIN):
                    n=ntrain if train else 8784-h
                    os_=np.empty(n,dtype=np.int64);b=np.empty(n,dtype=np.int64)
                    x=np.empty((n,20));y=np.empty((n,3)) if train else None
                    prior=-1
                    for i in range(n):
                        row=next(rr);assert row[:3]==[sym,part,str(h)]
                        o,k,xx,yy=decode(row,train)
                        lo,cut=(1578441600,DEV) if train else (DEV,END)
                        assert o%3600==0 and o>prior and o>=lo and o-168*3600-300>=1577836800 and o+h*3600<cut
                        if train:y[i]=yy
                        else:assert o==DEV+3600*i and yy is None
                        os_[i]=o;b[i]=k;x[i]=xx;prior=o
                    data[sym,part,h]=(os_,b,x,y)
        assert next(rr,None) is None
    for part in ("train","development"):
        for h in HS:
            a=data[SYMS[0],part,h];b=data[SYMS[1],part,h]
            assert np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1])
    return data

def paired(data,part,h):
    a,b=[data[s,part,h] for s in SYMS]
    bucket=a[1]
    hour=(2*math.pi/24)*(bucket%24)
    day=(2*math.pi/7)*(bucket//24)
    x=np.column_stack((a[2],b[2],np.sin(hour),np.cos(hour),np.sin(day),np.cos(day)))
    return a[0],bucket,x,np.column_stack((a[3],b[3])) if part=="train" else None

def scale(train,dev=None):
    m=train.mean(axis=0)
    constant=np.all(train==train[0],axis=0)
    sd=np.sqrt(np.mean(np.square(train-m),axis=0))
    sd[constant]=0
    assert np.isfinite(m).all() and np.isfinite(sd).all() and np.all(sd[~constant]>0)
    def apply(x):
        z=(x-m)/np.where(constant,1.,sd)
        z[:,constant]=0.
        assert np.isfinite(z).all()
        return z
    return m,sd,apply(train),None if dev is None else apply(dev)

def seasonal(y,b):
    n=np.bincount(b,minlength=168)
    g=y.mean(axis=0)
    offset=np.column_stack([(np.bincount(b,weights=y[:,j],minlength=168)+24*g[j])/(n+24) for j in range(6)])
    offset[:,[0,3]]=0.
    assert n.sum()==len(y) and np.isfinite(offset).all()
    return g,n,offset

def stream(seed):
    while True:
        seed=(seed+0x9E3779B97F4A7C15)&MASK
        a=((seed^(seed>>30))*0xBF58476D1CE4E5B9)&MASK
        a=((a^(a>>27))*0x94D049BB133111EB)&MASK
        yield a^(a>>31)

def glorot(i,o,seed):
    r=stream(seed)
    u=np.fromiter(((next(r)>>11)*2.**-53 for _ in range(i*o)),dtype=np.float64,count=i*o)
    return ((2*u-1)*math.sqrt(6/(i+o))).reshape(i,o)

def orders(h,n):
    rng=stream(20261212+1000*h+100)
    result=[]
    for _ in range(6):
        p=np.arange(n,dtype=np.int64)
        for i in range(n-1,0,-1):
            j=next(rng)%(i+1);p[i],p[j]=p[j],p[i]
        assert np.array_equal(np.sort(p),np.arange(n))
        result.append(p)
    return result

def init(h,head,inputs=44,hidden=12):
    base=20261212+1000*h
    k=6 if head is None else 1
    return [glorot(inputs,hidden,base+2),np.zeros(hidden),glorot(hidden,k,base+(3 if head is None else 10+head)),np.zeros(k)]

def forward(x,p):
    w,b,v,c=p
    u=np.tanh(x@w+b)
    return u,u@v+c

def objective(x,y,p):
    total=0.
    for i in range(0,len(x),256):
        e=forward(x[i:i+256],p)[1]-y[i:i+256]
        total+=float(np.sum(e*e))
    return total/y.size+.001*(float(np.sum(p[0]**2))+float(np.sum(p[2]**2)))

def grad(x,y,p):
    u,pred=forward(x,p)
    e=2*(pred-y)/y.size
    d=(e@p[2].T)*(1-u*u)
    return [x.T@d+.002*p[0],d.sum(axis=0),u.T@e+.002*p[2],e.sum(axis=0)]

class Adam:
    def __init__(self,p):
        self.m=[np.zeros_like(a) for a in p]
        self.v=[np.zeros_like(a) for a in p]
        self.b1=self.b2=1.
        self.steps=0
    def step(self,p,g):
        self.steps+=1;self.b1*=.9;self.b2*=.999
        self.m=[.9*m+.1*a for m,a in zip(self.m,g)]
        self.v=[.999*v+.001*a*a for v,a in zip(self.v,g)]
        for a,m,v in zip(p,self.m,self.v):
            a-=.003*(m/(1-self.b1))/(np.sqrt(v/(1-self.b2))+1e-8)
            assert np.isfinite(a).all()

def train(x,y,p,perms):
    opt=Adam(p);epochs=[]
    for order in perms:
        for i in range(0,len(order),256):
            ix=order[i:i+256]
            opt.step(p,grad(x[ix],y[ix],p))
        epochs.append((opt.steps,objective(x,y,p)))
    assert opt.steps==6*((len(x)+255)//256)
    return epochs

def ridge(x,y,constant):
    n=len(x);mean=y.mean(axis=0)
    gram=x.T@x/n+.1*np.eye(x.shape[1])
    rhs=x.T@(y-mean)/n
    l=np.linalg.cholesky(gram)
    beta=np.linalg.solve(l.T,np.linalg.solve(l,rhs))
    beta[constant,:]=0
    residual=np.max(np.abs(gram@beta-rhs),axis=0)
    bound=1e-8*(1+np.max(np.abs(rhs),axis=0))
    assert np.isfinite(beta).all() and np.all(residual<=bound)
    return mean,beta,residual,bound,gram,rhs

def references(path,activity):
    expected="c6896313046679e290dcee63c9042407d1650882aa8c2f8449652220a9174791" if activity else "e745cc22c8a59e8c97dd03ef7baebf59bb370d34be244c7504ba3a662ce69960"
    assert digest(path)==expected
    targets=("quote","trades") if activity else ("return","rv","quote","trades")
    recipes=("persistence","champion","seasonal_own","joint_activity","own_volatility","cross_activity","combined","seasonal_combined") if activity else ("reference","training_mean","calendar_mean","multiscale","ridge_l1","ridge_l10")
    out={};n=0
    with path.open(encoding="ascii",newline="") as f:
        rr=reader(f,["symbol","horizon_hours","target","recipe","origin_epoch","prediction"])
        for sym in SYMS:
            for h in HS:
                for target in targets:
                    chosen=("seasonal_combined" if h==24 and (sym==SYMS[0] or target=="quote") else "seasonal_own") if activity else ("multiscale" if h==1 else "ridge_l10")
                    for i in range(8784-h):
                        o=DEV+3600*i
                        for recipe in recipes:
                            row=next(rr);assert len(row)==6 and row[:5]==[sym,str(h),target,recipe,str(o)]
                            v=finite(row[5]);assert target=="return" or v>=0
                            if target=="rv":assert v>=EPS
                            if h!=168 and (activity or target=="rv") and recipe==chosen:
                                key=(sym,h,target,o);assert key not in out;out[key]=v
                            n+=1
        assert next(rr,None) is None
    assert n==(1117984 if activity else 1676976)
    return out

def inverse(q,mean,sd,off,j):
    z=mean[j]+sd[j]*q+off
    assert np.isfinite(z).all()
    p=np.maximum(EPS,np.exp(z)) if j%3==0 else np.maximum(0,np.expm1(z))
    assert np.isfinite(p).all()
    return p

def write(p,header,rows):
    with p.open("w",encoding="ascii",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)

def selftest():
    s=stream(0);assert [next(s) for _ in range(3)]==[0xe220a8397b1dcdaf,0x6e789e6aa1b965f4,0x06c45d188009454f]
    pp=orders(1,257);assert all(np.array_equal(a,b) for a,b in zip(pp,orders(1,257)))
    assert not np.array_equal(pp[0],pp[1])
    assert all(np.array_equal(init(6,None)[0],init(6,j)[0]) for j in range(6))
    assert sum(a.size for a in init(6,None))==618 and sum(a.size for a in init(6,0))==553
    x=np.array([[.2,-.7],[.8,.1],[-.4,.9]])
    y=np.array([[.3,-.4],[.7,.6],[-.2,.1]])
    p=[glorot(2,3,4),np.zeros(3),glorot(3,2,5),np.zeros(2)]
    g=grad(x,y,p)
    for a,b in zip(p,g):
        for ix in np.ndindex(a.shape):
            old=a[ix];a[ix]=old+1e-5;plus=objective(x,y,p)
            a[ix]=old-1e-5;minus=objective(x,y,p);a[ix]=old
            num=(plus-minus)/2e-5
            assert abs(num-b[ix])<=1e-7+1e-6*abs(b[ix])
    p=[np.array([1.,-1.])];adam=Adam(p)
    adam.step(p,[np.array([2.,-3.])])
    first=np.array([1.-.003*2/(2+1e-8),-1.+.003*3/(3+1e-8)])
    np.testing.assert_allclose(p[0],first,rtol=0,atol=1e-14)
    adam.step(p,[np.array([-1.,1.])])
    m=np.array([.9*.2-.1,-.9*.3+.1])/(1-.9**2)
    v=np.array([.999*.004+.001,.999*.009+.001])/(1-.999**2)
    np.testing.assert_allclose(p[0],first-.003*m/(np.sqrt(v)+1e-8),rtol=0,atol=1e-14)
    assert adam.steps==2
    p=init(1,0,2,3)
    xx=(np.arange(514).reshape(257,2)%13)/13.
    yy=(np.arange(257)[:,None]%7)/7.
    assert [n for n,_ in train(xx,yy,p,pp)]==[2,4,6,8,10,12]
    row=["1"]*26;row[:6]=["BTCUSDT","development","1",str(DEV),"0","0"]
    a=decode(row,False);row[22:]=["bad"]*4;assert a==decode(row,False)
    m,sd,z,dz=scale(np.ones((2,3)),np.full((1,3),5.))
    assert np.all(sd==0) and np.all(z==0) and np.all(dz==0)
    assert inverse(np.array([100.]),m,sd,0,0)[0]==np.exp(1.)
    yy=np.tile(np.array([1.,2.,3.,1.,2.,3.]),(2,1));yy[1,1]=4.
    gg,n,off=seasonal(yy,np.array([0,1]))
    assert gg[1]==3. and off[0,1]==74/25 and off[2,1]==3. and off[0,0]==0.
    print("PASS_C055_PREDICT_REPLAY_SYNTHETIC")

def main():
    paths=list(map(pathlib.Path,sys.argv[1:]))
    assert len(paths)==11
    blind,c047,c049,*tail=paths
    outputs=tail[:-1];out=tail[-1]
    assert len(outputs)==len(FIELDS)
    out.mkdir(parents=True,exist_ok=True)
    data=load(blind)
    refs=references(c047,False);activity=references(c049,True)
    assert not refs.keys()&activity.keys();refs.update(activity);assert len(refs)==157926
    checks=defaultdict(lambda:[0,0.])
    ridge_summary=[];epoch_summary=[]
    def equal(k,a,b):
        assert a==b,k;checks[k][0]+=1
    def near(k,a,b,atol=1e-10,rtol=1e-8):
        a=finite(a);b=finite(b);e=abs(a-b)
        assert e<=atol+rtol*abs(b),(k,e)
        checks[k][0]+=1;checks[k][1]=max(checks[k][1],e)
    with ExitStack() as stack:
        rr={name:reader(stack.enter_context(path.open(encoding="ascii",newline="")),FIELDS[name].split(",")) for name,path in zip(FIELDS,outputs)}
        def take(name,key):
            row=next(rr[name]);assert len(row)==len(FIELDS[name].split(","))
            equal(name+":key",row[:len(key)],list(map(str,key)))
            return row[len(key):]
        def params(h,model,j,values,mlp=False):
            result=[]
            for i,v in enumerate(values):
                a,=take("parameters.csv",(h,model,j,i))
                near("mlp_parameter" if mlp else "linear_parameter",a,v,1e-7 if mlp else 1e-10,1e-6 if mlp else 1e-8)
                result.append(float(a))
            return np.array(result)
        predictions={};fits=steps=0
        for h in HS[:3]:
            _,tb,tx,ty=paired(data,"train",h)
            do,db,dx,dy=paired(data,"development",h)
            assert dy is None
            nt=len(tx);nd=len(dx)
            mx,sx,x,d=scale(tx,dx)
            w=glorot(44,16,20261212+1000*h+1)
            mp,sp,p,dp=scale(np.tanh(x@w),np.tanh(d@w))
            g,n,off=seasonal(ty,tb)
            my,sy,y,_=scale(ty-off[tb])
            for kind,m,s in (("input",mx,sx),("projection",mp,sp),("residual",my,sy)):
                for j,(a,b) in enumerate(zip(m,s)):
                    av,bv=take("scaling.csv",(h,kind,j))
                    near("scale_mean",av,a);near("scale_sd",bv,b)
                    assert (float(bv)==0)==(b==0) and float(bv)>=0
            for j in range(6):
                a,=take("calibration.csv",(h,j,-1,nt));near("calibration_offset",a,g[j])
                if j%3:
                    for k in range(168):
                        a,=take("calibration.csv",(h,j,k,n[k]));near("calibration_offset",a,off[k,j])
            params(h,"projection",-1,w.ravel())
            q=np.empty((nd,6,4))
            for k,(model,train_x,dev_x,constant) in enumerate((
                ("joint_ridge",x,d,sx==0),
                ("random_feature_ridge",np.column_stack((x,p)),np.column_stack((d,dp)),np.r_[sx==0,sp==0]))):
                a,b,res,bound,gram,rhs=ridge(train_x,y,constant)
                q[:,:,k]=dev_x@b+a
                for j in range(6):
                    obs=params(h,model,j,np.r_[a[j],b[:,j]])
                    assert np.all(obs[1:][constant]==0)
                    r,=take("diagnostics.csv",(h,model,j,nt,train_x.shape[1]))
                    assert 0<=finite(r)<=bound[j]
                    assert np.max(np.abs(gram@obs[1:]-rhs[:,j]))<=bound[j]
                    checks["ridge_residual_bound"][0]+=1;fits+=1
                ridge_summary.append((h,model,6,format(float(res.max()),".17e")))
            perms=orders(h,nt)
            for e,order in enumerate(perms,1):
                sha,=take("permutations.csv",(h,e,nt))
                equal("permutation_digest",sha,hashlib.sha256(order.astype("<u8").tobytes(order="C")).hexdigest())
            for j in range(7):
                joint=j==6;head=None if joint else j;model="joint_mlp" if joint else "single_mlp";idx=-1 if joint else j
                net=init(h,head)
                target=y if joint else y[:,j:j+1]
                ep=train(x,target,net,perms)
                for e,(s,obj) in enumerate(ep,1):
                    observed,=take("epochs.csv",(h,model,idx,e,s))
                    near("epoch_objective",observed,obj,1e-7,1e-6)
                steps+=ep[-1][0];fits+=1
                epoch_summary.append((h,model,idx,len(ep),ep[-1][0],format(ep[-1][1],".17e")))
                params(h,model,idx,np.concatenate([a.ravel() for a in net]),True)
                v=forward(d,net)[1]
                if joint:q[:,:,3]=v
                else:q[:,j,2]=v[:,0]
            assert np.isfinite(q).all()
            raw=np.empty_like(q)
            for j in range(6):
                for k in range(4):raw[:,j,k]=inverse(q[:,j,k],my,sy,off[db,j],j)
            predictions[h]=(do,q,raw)
        tasks=0
        for s,sym in enumerate(SYMS):
            for h in HS[:3]:
                origins,q,raw=predictions[h]
                for t,target in enumerate(HEADS):
                    tasks+=1;j=3*s+t
                    for i,o in enumerate(origins):
                        key=(sym,h,target,int(o))
                        z,p=take("forecasts.csv",key+("prior_reference",))
                        assert z==""
                        equal("prior_reference_prediction",finite(p),refs.pop(key))
                        for k,recipe in enumerate(REC[1:]):
                            z,p=take("forecasts.csv",key+(recipe,))
                            mlp=k>=2
                            near("mlp_normalized" if mlp else "ridge_normalized",z,q[i,j,k],1e-7 if mlp else 1e-10,1e-6 if mlp else 1e-8)
                            v=finite(p);assert v>=(EPS if t==0 else 0)
                            near("mlp_raw" if mlp else "ridge_raw",v,raw[i,j,k],(1e-9 if mlp else 1e-10) if t==0 else 1e-5,1e-5 if mlp else 1e-8)
        assert not refs and (tasks,fits,steps)==(18,57,15876)
        assert all(next(r,None) is None for r in rr.values())
    required={"forecasts.csv:key":789630,"prior_reference_prediction":157926,"ridge_normalized":315852,"ridge_raw":315852,"mlp_normalized":315852,"mlp_raw":315852,"scale_mean":198,"scale_sd":198,"calibration_offset":2034,"linear_parameter":4020,"mlp_parameter":11808,"epoch_objective":126,"permutation_digest":18,"ridge_residual_bound":36}
    for k,n in required.items():assert checks[k][0]==n,(k,checks[k][0],n)
    assert checks["parameters.csv:key"][0]==15828
    write(out/"replay.csv",["quantity","comparison_count","max_abs_discrepancy"],[(k,n,format(e,".17e")) for k,(n,e) in sorted(checks.items())])
    write(out/"ridge-summary.csv",["horizon_hours","model","fits","max_normal_residual"],ridge_summary)
    write(out/"epoch-summary.csv",["horizon_hours","model","head_index","epochs","steps","final_train_objective"],epoch_summary)
    names=["blind.csv","c047.csv","c049.csv",*FIELDS]
    write(out/"fingerprints.csv",["artifact","sha256"],[(n,digest(p)) for n,p in zip(names,paths[:-1])])
    print("PASS_C055_PREDICT_REPLAY 18 57 789630 198 2034 15828 126 15876 18 zero assessment")

if __name__=="__main__":
    if sys.argv[1:]==["--selftest"]:selftest()
    else:main()

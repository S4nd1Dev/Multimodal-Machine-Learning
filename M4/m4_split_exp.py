import numpy as np, pandas as pd, json, re, time
from pathlib import Path
from PIL import Image
import sys; R=Path(sys.argv[1] if len(sys.argv)>1 else 'Multimodal-Machine-Learning'); DIR=R/'M1/m1_pipeline'; C=R/'M1/cache'
OUT=Path(sys.argv[2] if len(sys.argv)>2 else '.'); OUT.mkdir(exist_ok=True)
l2=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
tr=pd.read_csv(DIR/'train.csv'); va=pd.read_csv(DIR/'val.csv')
df=pd.concat([tr.assign(src='train'),va.assign(src='val')],ignore_index=True)
L=lambda n:l2(np.load(C/n).astype(np.float32))
IMG=np.vstack([L('train_img.npy'),L('val_img.npy')]); TID=np.vstack([L('train_txt_id.npy'),L('val_txt_id.npy')]); TEN=np.vstack([L('train_txt_en.npy'),L('val_txt_en.npy')])
N=len(df); print(N, IMG.shape)
# ---- groups: near-dup image (dHash<=5) + duplicate captions (exact) + Jaccard>=0.8 on tokens
imap={}
for p in (DIR/'images').iterdir():
    if p.is_file(): imap[p.stem]=p; imap[p.name]=p
def dh(p):
    a=np.asarray(Image.open(p).convert('L').resize((9,8),Image.Resampling.LANCZOS)); return (a[:,1:]>a[:,:-1]).flatten()
t0=time.time(); H=np.array([dh(imap[str(f)]) for f in df['image_id']]); print('dhash',round(time.time()-t0,1))
par=list(range(N))
def find(a):
    while par[a]!=a: par[a]=par[par[a]]; a=par[a]
    return a
def union(a,b):
    a,b=find(a),find(b)
    if a!=b: par[b]=a
nimg=0
Hp=H.astype(np.uint8)
for i in range(N):
    d=(Hp[i+1:]!=Hp[i]).sum(1); 
    for j in np.where(d<=5)[0]: union(i,i+1+j); nimg+=1
norm=lambda s:re.sub(r'\s+',' ',str(s).strip().lower())
ntxt=0
for col in ['caption_id','caption_en']:
    seen={}
    for i,s in enumerate(df[col]):
        k=norm(s)
        if k in seen: union(seen[k],i); ntxt+=1
        else: seen[k]=i
    toks=[frozenset(re.findall(r'\w+',norm(s))) for s in df[col]]
    inv={}
    for i,t in enumerate(toks):
        cand=set()
        for w in t:
            for j in inv.get(w,[]): cand.add(j)
        for j in cand:
            tj=toks[j]; u=len(t|tj)
            if u and len(t&tj)/u>=0.8: union(j,i); ntxt+=1
        for w in t: inv.setdefault(w,[]).append(i)
grp=np.array([find(i) for i in range(N)])
ug,cnt=np.unique(grp,return_counts=True)
print('img pairs',nimg,'txt links',ntxt,'groups',len(ug),'multi-member groups',(cnt>1).sum(),'items in multi groups',cnt[cnt>1].sum(),'max',cnt.max())
df['group']=grp; df[['image_id','category','src','group']].to_csv(OUT/'groups.csv',index=False)

# ---- evaluation
def ranks(S):  # rows queries, diag = truth ; pessimistic
    return (S>=np.diag(S)[:,None]).sum(1)
def metr(S):
    r=ranks(S); return dict(R1=np.mean(r<=1),R5=np.mean(r<=5),R10=np.mean(r<=10),mAP10=np.mean(np.where(r<=10,1/r,0.)))
def csls(s,k=10):
    k=min(k,s.shape[0]); return 2*s-np.sort(s,1)[:,-k:].mean(1,keepdims=True)-np.sort(s,0)[-k:,:].mean(0,keepdims=True)
I=np.eye(512,dtype=np.float32)
def fit_all(tri):
    mi,mid,men=IMG[tri].mean(0,keepdims=True),TID[tri].mean(0,keepdims=True),TEN[tri].mean(0,keepdims=True)
    imc,idc,enc=l2(IMG[tri]-mi),l2(TID[tri]-mid),l2(TEN[tri]-men)
    u,_,vt=np.linalg.svd(idc.T@l2(.6*enc+.4*imc)+18*I,full_matrices=False); Rid=(u@vt).astype(np.float32)
    # ridge adapter: ID text -> image space (closed form), lambda fixed =1.0
    X=TID[tri]; Y=IMG[tri]; W=np.linalg.solve(X.T@X+1.0*np.eye(512,dtype=np.float32),X.T@Y).astype(np.float32)
    return mi,mid,Rid,W
def scores(tei,fit):
    mi,mid,Rid,W=fit
    S0=IMG[tei]@TID[tei].T   # rows image, cols text
    imc=l2(IMG[tei]-mi); idc=l2(TID[tei]-mid); p=l2(.35*idc+.65*(idc@Rid))
    S2=.5*(imc@p.T)+.5*S0
    Sa=IMG[tei]@l2(TID[tei]@W).T
    return {'V0 (tanpa pelatihan)':S0,'V2 Procrustes+V0':S2,'V2 + CSLS':csls(S2),'Adapter ridge':Sa,'Adapter ridge + CSLS':csls(Sa)}
def split_random(rng,frac):
    idx=rng.permutation(N); n=int(round(frac*N)); return idx[n:],idx[:n]
def split_grouped(rng,frac):
    gs=rng.permutation(ug); te=[]; tot=0; target=int(round(frac*N)); gsz=dict(zip(ug,cnt)); chosen=set()
    for g in gs:
        if tot>=target: break
        chosen.add(g); tot+=gsz[g]
    m=np.isin(grp,list(chosen)); return np.where(~m)[0],np.where(m)[0]
def leak_rate(tri,tei):
    # share of held-out items that have a duplicate/near-dup partner in training portion (same group)
    gtr=set(grp[tri]); return float(np.mean([g in gtr for g in grp[tei]]))
FR=0.2; RUNS=20
rows=[]; cat_rows=[]; leaks=[]
for kind,fn in [('random',split_random),('grouped',split_grouped)]:
    for run in range(RUNS):
        rng=np.random.default_rng(42+run); tri,tei=fn(rng,FR)
        assert len(set(tri)&set(tei))==0
        lk=leak_rate(tri,tei); leaks.append(dict(split=kind,run=run,n_train=len(tri),n_test=len(tei),leak=lk))
        S=scores(tei,fit_all(tri))
        for m,Sm in S.items():
            for dname,SS in [('ID→G',Sm.T),('G→ID',Sm)]:
                d=metr(SS); rows.append(dict(split=kind,run=run,method=m,direction=dname,**d))
            if m in ('V0 (tanpa pelatihan)','V2 + CSLS'):
                r=ranks(Sm.T)  # ID->G
                for c in df.loc[tei,'category'].unique():
                    msk=(df.loc[tei,'category']==c).values
                    cat_rows.append(dict(split=kind,run=run,method=m,category=c,n=int(msk.sum()),hit=int((r[msk]<=1).sum())))
res=pd.DataFrame(rows); res.to_csv(OUT/'split_results_runs.csv',index=False)
pd.DataFrame(leaks).to_csv(OUT/'split_leak.csv',index=False)
pd.DataFrame(cat_rows).to_csv(OUT/'split_category.csv',index=False)
agg=res.groupby(['method','direction','split'])[['R1','R5','R10','mAP10']].agg(['mean','std']).round(3)
print(agg.to_string())
print(pd.DataFrame(leaks).groupby('split')[['n_train','n_test','leak']].mean().round(3))
# official split (train->val) for reference
tri=np.where(df.src=='train')[0]; tei=np.where(df.src=='val')[0]
S=scores(tei,fit_all(tri)); off=[]
for m,Sm in S.items():
    for dname,SS in [('ID→G',Sm.T),('G→ID',Sm)]: off.append(dict(method=m,direction=dname,**metr(SS)))
pd.DataFrame(off).round(3).to_csv(OUT/'split_official.csv',index=False); print(pd.DataFrame(off).round(3).to_string()); print('official leak',leak_rate(tri,tei))
# ---- summary random vs grouped (R@1 and mAP10), Welch SE
sm=[]
for (m,d),g in res.groupby(['method','direction']):
    for met in ['R1','R10','mAP10']:
        a=g[g.split=='random'][met].values; b=g[g.split=='grouped'][met].values
        diff=a.mean()-b.mean(); se=np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b))
        sm.append(dict(method=m,direction=d,metric=met,random_mean=a.mean(),random_sd=a.std(ddof=1),grouped_mean=b.mean(),grouped_sd=b.std(ddof=1),diff=diff,se=se,z=diff/se))
pd.DataFrame(sm).round(4).to_csv(OUT/'split_summary.csv',index=False)
print(pd.DataFrame(sm).round(3).query("metric=='R1'").to_string())

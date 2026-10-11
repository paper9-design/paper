"""95% bootstrap CIs for the EMBER temporal split (C3).
    python extended/ci_ember_temporal.py pe_section_headers.csv ember_first_sections.csv
"""
import sys
import pandas as pd, numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, roc_curve
K=['first_entropy','first_size','first_vsize']
d=pd.read_csv(sys.argv[2] if len(sys.argv)>2 else 'ember_first_sections.csv',keep_default_na=False,na_values=[''])
# share of files whose first section is unique
c=d.groupby(K).sha256.transform('size'); print('unique share mal %.3f ben %.3f'%((c[d.label==1]==1).mean(),(c[d.label==0]==1).mean()))
o=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else 'pe_section_headers.csv').drop_duplicates(); cf=o.groupby('hash').malware.nunique(); o=o[~o.hash.isin(cf[cf>1].index)]
o=o.sort_values(['hash','virtual_address']).drop_duplicates('hash'); co=o.groupby(['entropy','size_of_data','virtual_size']).hash.transform('size')
print('PE unique share mal %.3f ben %.3f'%((co[o.malware==1]==1).mean(),(co[o.malware==0]==1).mean()))
d['log_raw']=np.log1p(d.first_size); d['log_vsize']=np.log1p(d.first_vsize); d['log_ratio']=d.log_vsize-d.log_raw
F={'E':['first_entropy'],'S':['log_raw','log_vsize','log_ratio'],'E+S':['first_entropy','log_raw','log_vsize','log_ratio']}
tr=d[d.subset=='train']; te=d[d.subset=='test'].reset_index(drop=True)
seen=set(map(tuple,tr[K].values)); nov=~np.array([tuple(r) in seen for r in te[K].values]); y=te.label.values
rng=np.random.default_rng(42)
def tpr(y,p,f): a,b,_=roc_curve(y,p); return b[a<=f].max()
rows=[]
for fn,c_ in F.items():
    m=XGBClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,n_jobs=2,random_state=42).fit(tr[c_].values,tr.label.values)
    p=m.predict_proba(te[c_].values)[:,1]
    for name,mask in [('all',np.ones(len(y),bool)),('unseen',nov)]:
        yy,pp=y[mask],p[mask]; pos=np.where(yy==1)[0]; neg=np.where(yy==0)[0]; A=[];T=[]
        for _ in range(500):
            i=np.concatenate([rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]); A.append(roc_auc_score(yy[i],pp[i])); T.append(tpr(yy[i],pp[i],0.01))
        rows.append(dict(features=fn,test=name,AUC=roc_auc_score(yy,pp),AUC_lo=np.percentile(A,2.5),AUC_hi=np.percentile(A,97.5),TPR1=tpr(yy,pp,0.01),TPR_lo=np.percentile(T,2.5),TPR_hi=np.percentile(T,97.5)))
    print(fn,flush=True)
r=pd.DataFrame(rows); import os; os.makedirs('results_ci',exist_ok=True); r.to_csv('results_ci/c3_ember_temporal_ci.csv',index=False); print(r.round(3).to_string())

from pathlib import Path
import hashlib, pickle, json, collections, warnings
import numpy as np
import pandas as pd
from pandas.compat import pickle_compat
from sklearn.model_selection import StratifiedGroupKFold
PATH=Path('LSWMD.pkl')
EXPECTED='1d04fccb3dd3176b276878b926b20fead7e077c5751e4d353ea9741a5e7b5c65'
with PATH.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==EXPECTED
# Exact verified legacy protocol-2 file globals; reject any other global.
ALLOWED={('pandas.core.frame','DataFrame'),('pandas.core.internals','BlockManager'),('pandas.indexes.base','_new_Index'),('pandas.indexes.base','Index'),('pandas.indexes.range','RangeIndex'),('numpy.core.multiarray','_reconstruct'),('numpy.core.multiarray','scalar'),('numpy','ndarray'),('numpy','dtype'),('__builtin__','slice')}
class RestrictedWaferLoader(pickle_compat.Unpickler):
 def find_class(self,m,n):
  if (m,n) not in ALLOWED:raise pickle.UnpicklingError('Unexpected global: '+m+'.'+n)
  return super().find_class(m,n)
 def persistent_load(self,pid):raise pickle.UnpicklingError('persistent ID forbidden')
print('Loading pinned hash with restricted loader...',flush=True)
with warnings.catch_warnings():
 warnings.simplefilter('ignore',DeprecationWarning)
 with PATH.open('rb') as f:df=RestrictedWaferLoader(f,encoding='latin1').load()
print('Loaded table',df.shape,df.dtypes,flush=True)
assert type(df) is pd.DataFrame and df.shape==(811457,6)
assert set(df.columns)=={'waferMap','dieSize','lotName','waferIndex','trianTestLabel','failureType'}
def label(x):
 a=np.asarray(x).reshape(-1)
 if a.size==0:return ''
 if a.size==1:return str(a[0])
 raise ValueError('Unexpected multi-label '+str(x))
labels=df.failureType.map(label)
split=df.trianTestLabel.map(label)
print('RAW LABELS',labels.value_counts().to_dict(),flush=True)
print('LOT COUNT',df.lotName.nunique(),'VENDOR SPLIT',split.value_counts().to_dict(),flush=True)
print('LABEL CROSS TAB',pd.crosstab(labels,split).to_string(),flush=True)
valid=labels!=''
classes=sorted(set(labels[valid]));assert len(classes)==9 and 'none' in classes
# Hash every labeled map, including none, so conflicting labels across classes can be removed.
# Hash shape and uint8 content; shape is preserved and no resizing is performed.
meta=[]; invalid=[]
for i in np.flatnonzero(valid.to_numpy()):
 arr=np.asarray(df.waferMap.iat[i])
 if arr.ndim!=2 or not arr.size or not np.isin(arr,[0,1,2]).all() or not np.any(arr>0):
  invalid.append(int(i));continue
 arr=np.ascontiguousarray(arr,dtype=np.uint8)
 digest=hashlib.sha256(np.array(arr.shape,dtype='<i8').tobytes()+arr.tobytes()).hexdigest()
 meta.append((int(i),str(df.lotName.iat[i]),labels.iat[i],split.iat[i],int(arr.shape[0]),int(arr.shape[1]),int(np.count_nonzero(arr)),int(np.count_nonzero(arr==2)),digest))
m=pd.DataFrame(meta,columns=['source_row','lot','label','vendor_split','height','width','die_count','fail_count','map_sha256'])
assert not m.lot.eq('').any()
dup_sizes=m.groupby('map_sha256').size()
conflicts=m.groupby('map_sha256').label.nunique()
bad=conflicts[conflicts>1].index
conf_m=m[m.map_sha256.isin(bad)]
print('Invalid labeled maps',len(invalid),'Duplicate rows beyond first',int((dup_sizes-1).sum()),'duplicate hash groups',int((dup_sizes>1).sum()),'conflicting hash groups',len(bad),'conflicting rows',len(conf_m),flush=True)
print('Conflict class counts',conf_m.label.value_counts().to_dict(),flush=True)
# Analyze eight known defect classes; no-defect is excluded from this task after cross-label conflict audit.
d=m[~m.map_sha256.isin(bad)&m.label.ne('none')].sort_values('source_row').drop_duplicates('map_sha256').reset_index(drop=True)
assert d.map_sha256.is_unique
classes=sorted(d.label.unique().tolist());assert len(classes)==8
# Nested lot-group split: held-out 1st fold of 5 (seed 42); validation 1st fold of 4 (seed 43) within development.
first=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
dev,test=next(first.split(d,d.label,d.lot))
inner=StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=43)
tr,va=next(inner.split(d.iloc[dev],d.label.iloc[dev],d.lot.iloc[dev]))
d['split']='test';d.loc[dev[tr],'split']='train';d.loc[dev[va],'split']='validation'
groups={s:set(d.loc[d.split.eq(s),'lot']) for s in ['train','validation','test']}
assert not groups['train']&groups['validation'] and not groups['train']&groups['test'] and not groups['validation']&groups['test']
counts=pd.crosstab(d.label,d.split).reindex(index=classes,columns=['train','validation','test'],fill_value=0)
print('Final unique defect map count',len(d),'lots',d.lot.nunique(),'split rows',d.split.value_counts().to_dict(),'split lots',{x:len(y) for x,y in groups.items()},flush=True)
print(counts.to_string(),flush=True)
assert counts.min().min()>0
# Save manifest and a compact feature set using only per-image attributes; no lot/index/shape predictors in default model.
# Features: proportion of failing dies; spatial distribution via radial rings, local edge distance and angular sectors; shape of defect cloud.
from scipy.ndimage import distance_transform_edt
def features(arr):
 arr=np.asarray(arr)
 die=arr>0; fail=arr==2; nf=int(fail.sum()); n=int(die.sum())
 assert n>0
 yy,xx=np.indices(arr.shape,dtype=float)
 cy,cx=np.mean(np.where(die),axis=1)
 yy=yy-cy;xx=xx-cx;r=np.hypot(yy,xx);rmax=max(1.,float(r[die].max()));rad=r/rmax
 edge=distance_transform_edt(np.pad(die,1))[1:-1,1:-1]; emax=max(float(edge.max()),1.);edge/=emax
 angle=(np.arctan2(yy,xx)+np.pi)/(2*np.pi)
 f={'defect_fraction':nf/n}
 for name,mask in [(f'radial_{j}',die&(rad>=lo)&(rad<hi)) for j,(lo,hi) in enumerate([(0,.25),(.25,.5),(.5,.75),(.75,1.0000001)])]+[(f'angular_{j}',die&(angle>=j/8)&(angle<(j+1)/8 if j<7 else angle<=1)) for j in range(8)]+[('near_edge',die&(edge<=.25)),('interior',die&(edge>.25))]:
  cnt=int(mask.sum());nff=int((fail&mask).sum()); f[name+'_rate']=nff/max(cnt,1); f[name+'_share']=nff/max(nf,1)
 # Normalized directional centroid, radial moments, covariance-based anisotropy, no raw height/width/lot/index.
 if nf:
  xy=np.column_stack([xx[fail]/rmax,yy[fail]/rmax]);center=xy.mean(axis=0)
  eig=np.linalg.eigvalsh((xy-center).T@(xy-center)/nf)
  f.update(centroid_r=float(np.linalg.norm(center)),radial_mean=float(rad[fail].mean()),radial_std=float(rad[fail].std()),edge_mean=float(edge[fail].mean()),anisotropy=float((eig[1]-eig[0])/max(eig.sum(),1e-12)),spread=float(eig.sum()))
 else:f.update(centroid_r=0.,radial_mean=0.,radial_std=0.,edge_mean=0.,anisotropy=0.,spread=0.)
 return f
cols=[]
for i in d.source_row:
 cols.append(features(df.waferMap.iat[i]))
 if len(cols)%5000==0: print('features',len(cols),'/',len(d),flush=True)
feat=pd.DataFrame(cols);assert np.isfinite(feat).all().all()
allfeat=pd.concat([d,feat],axis=1)
allfeat.to_csv('wm811k_features.csv',index=False);d.to_csv('wm811k_split_manifest.csv',index=False)
# Examples: choose deterministic first training wafer in each class, not holdout, no source redistribution.
# Store as images for private educational report; not raw dataset upload.
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
cmap=ListedColormap(['#f1f4f3','#3c6d85','#e26a35'])
fig,axs=plt.subplots(2,4,figsize=(10,5))
for ax,lab in zip(axs.flat,classes):
 row=d[(d.label==lab)&(d.split=='train')].iloc[0]
 ax.imshow(df.waferMap.iat[int(row.source_row)],cmap=cmap,vmin=0,vmax=2,interpolation='nearest')
 ax.set_title(f'{lab}  |  {row.height}×{row.width}',fontsize=10);ax.axis('off')
fig.suptitle('WM-811K: one training example per defect pattern',fontsize=13);fig.tight_layout();fig.savefig('wm_training_examples.png',dpi=170,bbox_inches='tight');plt.close(fig)
result={'source': 'https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map', 'source_sha256':EXPECTED,'shape':list(df.shape),'labels':labels.value_counts().to_dict(),'lot_count':int(df.lotName.nunique()),'vendor_split':split.value_counts().to_dict(),'labeled':int(valid.sum()),'invalid_labeled':len(invalid),'duplicate_rows_beyond_first':int((dup_sizes-1).sum()),'duplicate_hash_groups':int((dup_sizes>1).sum()),'conflicting_hash_groups':len(bad),'conflicting_rows':len(conf_m),'conflict_class_counts':conf_m.label.value_counts().to_dict(),'cleaned_defect_maps':len(d),'cleaned_defect_lots':int(d.lot.nunique()),'split_counts':d.split.value_counts().to_dict(),'split_lots':{k:len(v) for k,v in groups.items()},'class_split':counts.to_dict(),'feature_names':feat.columns.tolist(),'n_features':feat.shape[1],'manifest_sha256':hashlib.file_digest(open('wm811k_split_manifest.csv','rb'),'sha256').hexdigest(),'features_sha256':hashlib.file_digest(open('wm811k_features.csv','rb'),'sha256').hexdigest()}
Path('wm_audit_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print('COMPLETE: audited and extracted features; test remains unscored.',flush=True)

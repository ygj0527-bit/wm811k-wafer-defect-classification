"""Reconstruct metrics from saved aggregate confusion matrix, optionally check regenerated predictions."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
r=json.load(open('wm_model_results.json')); a=json.load(open('wm_audit_results.json'))
cm=np.asarray(r['confusion_matrix']); classes=r['classes']
assert cm.shape==(8,8) and cm.sum()==r['test_n']==5083
assert a['n_features']==35 and sum(a['split_counts'].values())==25411
assert a['features_sha256']==r['feature_source_hash'] and a['manifest_sha256']==r['manifest_hash']
t=cm.sum(axis=1);p=cm.sum(axis=0);tp=np.diag(cm)
precision=tp/p; recall=tp/t; f1=2*tp/(t+p)
assert np.isclose(tp.sum()/cm.sum(),r['test']['accuracy'])
assert np.isclose(f1.mean(),r['test']['macro_f1'])
assert np.isclose(recall.mean(),r['test']['balanced_accuracy'])
for i, c in enumerate(r['per_class']):
 assert c['class']==classes[i] and c['support']==t[i]
 assert np.allclose([c['precision'],c['recall'],c['f1']],[precision[i],recall[i],f1[i]])
errors=cm.copy();np.fill_diagonal(errors,0)
ix=np.dstack(np.unravel_index(np.argsort(errors.ravel())[::-1][:5],errors.shape))[0]
out={'test_maps':int(cm.sum()),'correct':int(tp.sum()),'accuracy':float(tp.sum()/cm.sum()),
 'macro_f1':float(f1.mean()),'balanced_accuracy':float(recall.mean()),
 'class_metrics':[{'class':c,'support':int(t[i]),'recall':float(recall[i]),'precision':float(precision[i]),'f1':float(f1[i])} for i,c in enumerate(classes)],
 'top_confusions':[{'actual':classes[i],'predicted':classes[j],'count':int(cm[i,j])} for i,j in ix]}
pred=Path('wm_fixed_test_predictions.csv')
if pred.exists():
 d=pd.read_csv(pred)
 assert len(d)==len(d.map_sha256.unique())==r['test_n'] and d.lot.nunique()==r['test_lots']
 assert np.array_equal(confusion_matrix(d.label,d.prediction,labels=classes),cm)
 assert hashlib.sha256(pred.read_bytes()).hexdigest()==r['test_predictions_sha256']
 # Resample complete test lots to account for within-lot dependence.
 lot_mats=np.stack([confusion_matrix(g.label,g.prediction,labels=classes) for _,g in d.groupby('lot')])
 rng=np.random.default_rng(42); vals=[]
 for _ in range(2000):
  z=lot_mats[rng.integers(0,len(lot_mats),size=len(lot_mats))].sum(axis=0)
  den=z.sum(axis=0)+z.sum(axis=1)
  if np.all(den>0): vals.append([float(np.trace(z)/z.sum()),float((2*np.diag(z)/den).mean())])
 out['lot_bootstrap_95']={'n_replicates':len(vals),'accuracy':np.quantile(vals,[.025,.975],axis=0)[:,0].tolist(),'macro_f1':np.quantile(vals,[.025,.975],axis=0)[:,1].tolist()}
out['note']='Aggregate audit; optional lot bootstrap is descriptive uncertainty for this held-out population, not new-fab validation.'
Path('reports').mkdir(exist_ok=True);Path('reports/independent_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(out,ensure_ascii=False,indent=2))

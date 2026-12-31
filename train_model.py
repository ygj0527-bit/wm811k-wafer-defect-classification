"""R-002 fixed protocol: compare on validation, score held-out test once.
No raw wafer map, label, lot, source row, vendor split, absolute map dimensions,
wafer index, or exact hash is used as a predictor.
"""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix, classification_report
import matplotlib.pyplot as plt
p=Path('wm811k_features.csv')
audit=json.load(open('wm_audit_results.json'))
assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==audit['features_sha256']
d=pd.read_csv(p); assert len(d)==audit['cleaned_defect_maps'] and d.map_sha256.is_unique
assert all(d.groupby('lot').split.nunique()==1)
assert set(d.split)=={'train','validation','test'}
features=audit['feature_names'];assert all(col in d.columns for col in features)
assert not set(features)&{'source_row','lot','label','vendor_split','split','height','width','die_count','fail_count','map_sha256'}
assert features[0]=='defect_fraction'
classes=sorted(d.label.unique());assert len(classes)==8
train=d[d.split.eq('train')].copy();val=d[d.split.eq('validation')].copy()
assert set(train.label)==set(val.label)==set(classes)
# Predeclared candidate settings. Selection criterion: highest validation macro-F1,
# tie goes to simpler candidate. Use equal architecture for fraction-only / spatial.
def make_rf():return RandomForestClassifier(n_estimators=180,max_depth=12,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=2)
spec=[('majority',DummyClassifier(strategy='most_frequent'),['defect_fraction']),
      ('rf_fraction_only',make_rf(),['defect_fraction']),
      ('rf_spatial',make_rf(),features)]
def score(y,pred):
 return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,labels=classes,average='macro',zero_division=0)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'weighted_f1':float(f1_score(y,pred,labels=classes,average='weighted',zero_division=0))}
validation=[]
for name,model,cols in spec:
 model.fit(train[cols],train.label)
 pred=model.predict(val[cols])
 v={'model':name,'features':len(cols),**score(val.label,pred)};validation.append(v);print('VALIDATION',v,flush=True)
chosen=max(range(len(validation)),key=lambda i:(validation[i]['macro_f1'],-i))
name,model,cols=spec[chosen];print('SELECTED BEFORE TEST',name,flush=True)
test=d[d.split.eq('test')].copy()
assert set(test.label)==set(classes)
assert set(train.lot).isdisjoint(test.lot) and set(val.lot).isdisjoint(test.lot)
# Once: evaluate chosen model and a frozen train-majority baseline only.
baseline=spec[0][1]
pred=model.predict(test[cols]); probs=model.predict_proba(test[cols]); assert list(model.classes_)==classes
basepred=baseline.predict(test[['defect_fraction']])
m=score(test.label,pred);b=score(test.label,basepred)
cm=confusion_matrix(test.label,pred,labels=classes)
pr,rec,f1,sup=precision_recall_fscore_support(test.label,pred,labels=classes,zero_division=0)
per=[{'class':c,'precision':float(pr[i]),'recall':float(rec[i]),'f1':float(f1[i]),'support':int(sup[i])} for i,c in enumerate(classes)]
print('TEST SELECTED',m,'BASELINE',b,flush=True)
print(pd.DataFrame(per).round(4).to_string(index=False),flush=True)
assert cm.sum()==len(test)
predfile=test[['source_row','lot','map_sha256','label']].copy()
predfile['prediction']=pred
for i,c in enumerate(classes):predfile['p_'+c]=probs[:,i]
predfile.to_csv('wm_fixed_test_predictions.csv',index=False)
importance=[]
if hasattr(model,'feature_importances_'):
 importance=sorted([{'feature':c,'importance':float(v)} for c,v in zip(cols,model.feature_importances_)],key=lambda x:-x['importance'])
out={'feature_source_hash':audit['features_sha256'],'manifest_hash':audit['manifest_sha256'],'classes':classes,'validation':validation,'selected':name,'selected_features':cols,'test':m,'baseline_test':b,'test_n':len(test),'test_lots':int(test.lot.nunique()),'confusion_matrix':cm.tolist(),'per_class':per,'importance':importance,'test_predictions_sha256':hashlib.file_digest(open('wm_fixed_test_predictions.csv','rb'),'sha256').hexdigest(),'settings':{'n_estimators':180,'max_depth':12,'min_samples_leaf':3,'class_weight':'balanced','seed':42}}
Path('wm_model_results.json').write_text(json.dumps(out,indent=2),encoding='utf8')
fig,ax=plt.subplots(figsize=(8.5,7))
norm=cm/cm.sum(axis=1,keepdims=True);im=ax.imshow(norm,cmap='Blues',vmin=0,vmax=1)
ax.set_xticks(range(8),classes,rotation=45,ha='right');ax.set_yticks(range(8),classes);ax.set(xlabel='Predicted',ylabel='True',title='Held-out lot-disjoint test confusion matrix (row-normalized)')
for i in range(8):
 for j in range(8):ax.text(j,i,f'{norm[i,j]:.0%}\n({cm[i,j]})',ha='center',va='center',fontsize=8,color='white' if norm[i,j]>.55 else '#102b3e')
fig.colorbar(im,ax=ax,shrink=.8);fig.tight_layout();fig.savefig('wm_test_confusion.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(8.3,3.7));x=np.arange(8);ax.bar(x-.2,rec,width=.4,label='Recall',color='#087f5b');ax.bar(x+.2,pr,width=.4,label='Precision',color='#315c72')
ax.set_xticks(x,classes,rotation=30,ha='right');ax.set_ylim(0,1.05);ax.set_ylabel('Score');ax.legend();ax.set_title('Held-out performance by defect type');fig.tight_layout();fig.savefig('wm_class_metrics.png',dpi=160);plt.close(fig)
print('COMPLETE: frozen test evaluated once and written.',flush=True)

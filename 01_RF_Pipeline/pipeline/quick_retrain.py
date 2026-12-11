import numpy as np, joblib, step3_train_predict as S, rfpipe as R
ks=S.CONFIG["ks"]; names=R.feature_names(ks,True)
X,y,_=R.build_training_set(ks,extra=True,use_extra_labels=True,extra_dir=R.ROOT/"data"/"4_labels_extra_ALL2")
print(len(y),(y==0).sum(),(y==1).sum())
m=S.make_clf(); m.fit(X,y)
b={"model":m,"config":S.CONFIG,"feature_names":names,"class_ids":sorted(np.unique(y)),"ks":ks,"extra":True}
joblib.dump(b,R.MODEL_FILE,compress=3)
for st,fn in R.STAGES.items():
    f=R.GDIR/fn
    if not f.exists(): continue
    pts,lab=R.predict_cloud(f,b)
    R.write_ply(R.RESULTS/"predictions"/f"{f.stem}__pred.ply",pts,R.labels_to_rgb(lab))
    print(st,"stem",int((lab==0).sum()),"unsure",int((lab==-1).sum()),flush=True)

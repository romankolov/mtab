#!/usr/bin/env python3
"""Supervised per-recording note/position calibration probe for the user's dev set.

Uses reference-tab alignments to label predicted notes. Reports grouped time-block
cross-validation as a check, plus a full-set fit intended only for development
calibration. It is not a blind transcription evaluation.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
TOOLS=Path(__file__).resolve().parent;sys.path.insert(0,str(TOOLS))
from contextual_string_probe import feature_rows,read_predicted_jsonl  # noqa:E402
from user_tab_context_adapt import tg_events,sha256  # noqa:E402
from user_tab_audio_context_adapt import timbre_features  # noqa:E402
OPEN=[40,45,50,55,59,64]

def labels_for_pairs(ref,pred,offset,tol=.1):
    by_r={};by_p={}
    for i,r in enumerate(ref):by_r.setdefault(int(r[2]),[]).append((float(r[0])+offset,i,r))
    for j,p in enumerate(pred):by_p.setdefault(int(p[2]),[]).append((float(p[0]),j,p))
    labels=np.zeros(len(pred),dtype=np.int8);string=np.full(len(pred),-1,dtype=np.int8);used=[]
    for pitch,rs in by_r.items():
        ps=by_p.get(pitch,[]);i=j=0
        while i<len(rs) and j<len(ps):
            rt,ri,re=rs[i];pt,pj,pe=ps[j]
            if pt<rt-tol:j+=1
            elif rt<pt-tol:i+=1
            else:
                labels[pj]=1;string[pj]=int(re[3]);used.append((ri,pj));i+=1;j+=1
    return labels,string,used

def classify_probs(model,x,classes):
    raw=model.predict_proba(x) if len(x) else np.empty((0,len(classes)))
    p=np.zeros((len(x),6),dtype=np.float64)
    for j,c in enumerate(classes):p[:,int(c)]=raw[:,j]
    return p

def fit_models(x,presence,strings,idx):
    tr=np.asarray(idx,dtype=int)
    binary=HistGradientBoostingClassifier(max_iter=350,learning_rate=.05,max_leaf_nodes=31,l2_regularization=1.0,random_state=0)
    binary.fit(x[tr],presence[tr])
    pos=tr[presence[tr]==1]
    string_model=HistGradientBoostingClassifier(max_iter=350,learning_rate=.05,max_leaf_nodes=31,l2_regularization=1.0,random_state=0)
    string_model.fit(x[pos],strings[pos])
    return binary,string_model

def predict_classes(x,binary,string_model):
    posprob=binary.predict_proba(x)[:,list(binary.classes_).index(1)]
    probs=classify_probs(string_model,x,string_model.classes_.astype(int))
    midi=np.zeros(len(x),dtype=int) # caller replaces via closure below
    return posprob,probs

def score(ref,pred,labels,predicted_strings,threshold,pitch_shift,capo,offset):
    selected=[]
    for i,p in enumerate(pred):
        if labels[i]<threshold:continue
        s=int(predicted_strings[i]);fret=int(p[2])-OPEN[s]
        if not 0<=fret<=22:continue
        selected.append({'start':float(p[0]),'end':float(p[1]),'midi':int(p[2]),'string':s,'fret':fret})
    rmap={};pmap={}
    for r in ref:rmap.setdefault(int(r[2]),[]).append(r)
    for p in selected:pmap.setdefault(int(p['midi']),[]).append(p)
    matched=correct=0
    for pitch,rr in rmap.items():
        pp=sorted(pmap.get(pitch,[]),key=lambda z:z['start']);rr=sorted(rr,key=lambda z:z[0]);i=j=0
        while i<len(rr) and j<len(pp):
            rt=float(rr[i][0])+offset;pt=pp[j]['start']
            if pt<rt-.1:j+=1
            elif rt<pt-.1:i+=1
            else:
                matched+=1
                expected_fret=int(rr[i][2])-OPEN[int(rr[i][3])]
                if pp[j]['string']==int(rr[i][3]) and pp[j]['fret']==expected_fret:correct+=1
                i+=1;j+=1
    nref=len(ref);npred=len(selected)
    return {'predicted_after_filter':npred,'pitch_onset_matches':matched,'position_correct':correct,
            'pitch_onset_f1':2*matched/(nref+npred) if nref+npred else 0,
            'tab_position_f1':2*correct/(nref+npred) if nref+npred else 0,
            'position_accuracy_among_matches':correct/matched if matched else 0}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pair',nargs=5,action='append',metavar=('PRED_JSONL','TAB_TG','MONO_16K_WAV','PITCH_SHIFT','OFFSET'),required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--block-seconds',type=float,default=16.0)
    ap.add_argument('--output-threshold',type=float,default=None,help='Use this threshold for the full-fit development note list; defaults to the in-sample optimum.')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    overall=[]
    for k,(pred_s,tab_s,wav_s,shift_s,offset_s) in enumerate(args.pair,1):
        pred_path,tab,wav=Path(pred_s),Path(tab_s),Path(wav_s);shift=int(shift_s);offset=float(offset_s)
        ref,title=tg_events(tab,shift);pred=read_predicted_jsonl(pred_path)
        ctx,_=feature_rows(pred);audio=timbre_features(pred,wav,0.0);x=np.concatenate([np.asarray(ctx,dtype=np.float32),audio],axis=1)
        presence,strings,pairs=labels_for_pairs(ref,pred,offset)
        if len(np.unique(presence))<2 or len(np.unique(strings[presence==1]))<2:raise ValueError(f'{title}: insufficient classes')
        # Contiguous time-block CV; each held-out block is predicted only from other blocks.
        block=np.asarray([int(float(p[0])//args.block_seconds) for p in pred]);cv_presence=np.zeros(len(pred));cv_strings=np.zeros(len(pred),dtype=int)
        for b in np.unique(block):
            test=np.flatnonzero(block==b);train=np.flatnonzero(block!=b)
            if len(np.unique(presence[train]))<2 or len(np.unique(strings[(presence==1)&(np.isin(np.arange(len(pred)),train))]))<2:
                continue
            bm,sm=fit_models(x,presence,strings,train)
            cp,sp=predict_classes(x[test],bm,sm)
            cv_presence[test]=cp
            legal=np.ones((len(test),6),dtype=bool)
            for ii,idx in enumerate(test):
                midi=int(pred[idx][2]);legal[ii]=[(0<=midi-o<=22) for o in OPEN]
            cv_strings[test]=np.argmax(np.where(legal,sp,-1),axis=1)
        thresholds=[.35,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9]
        cv=[]
        for th in thresholds:
            cv.append({'threshold':th,**score(ref,pred,cv_presence,cv_strings,th,shift,2 if shift==2 else 0,offset)})
        bm,sm=fit_models(x,presence,strings,np.arange(len(pred)))
        fullp,fullsp=predict_classes(x,bm,sm)
        fulls=np.zeros(len(pred),dtype=int)
        for i,p in enumerate(pred):
            midi=int(p[2]);legal=[j for j,o in enumerate(OPEN) if 0<=midi-o<=22]
            fulls[i]=max(legal,key=lambda j:fullsp[i,j]) if legal else 0
        full=[]
        for th in thresholds:
            full.append({'threshold':th,**score(ref,pred,fullp,fulls,th,shift,2 if shift==2 else 0,offset)})
        best=max(full,key=lambda z:z['tab_position_f1'])
        output_threshold=best['threshold'] if args.output_threshold is None else args.output_threshold
        # Save full-data fitted notes for an explicitly development-only gallery.
        selected=[]
        for i,p in enumerate(pred):
            if fullp[i]<output_threshold:continue
            s=int(fulls[i]);fret=int(p[2])-OPEN[s]
            if 0<=fret<=22:selected.append({'start':p[0],'end':p[1],'midi':p[2],'string':s,'fret':fret})
        (args.out/f'n{k}.json').write_text(json.dumps(selected,indent=2)+'\n')
        record={'entry':k,'title':title,'reference_notes':len(ref),'candidate_notes':len(pred),'positive_aligned_candidates':int(presence.sum()),'training_label_fraction':float(presence.mean()),'model_in_sample_training_accuracy':{'note_presence':float(np.mean(bm.predict(x)==presence)),'string':float(np.mean(sm.predict(x[presence==1])==strings[presence==1]))},'cross_validation_threshold_0_5':next(v for v in cv if v['threshold']==.5),'cross_validation_threshold_sweep':cv,'full_fit_best_threshold':best,'full_fit_output_threshold':output_threshold,'cv_fit_position':{'block_seconds':args.block_seconds},'transcript_sha256':sha256(pred_path),'tab_sha256':sha256(tab)}
        overall.append(record)
        print(json.dumps({'title':title,'notes':len(ref),'candidates':len(pred),'aligned_labels':int(presence.sum()),'train_acc':record['model_in_sample_training_accuracy'],'cv_at_0.5':record['cross_validation_threshold_0_5'],'full_fit_best':best},ensure_ascii=False))
    (args.out/'calibration-results.json').write_text(json.dumps({'warning':'Full-fit scores are in-sample development results because the same exact tabs label the candidates. Use grouped CV fields for a less optimistic check.','block_seconds':args.block_seconds,'songs':overall},indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':main()

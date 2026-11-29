#!/usr/bin/env python3
"""Train an audio-timbre + phrase-context fingering prior from user tabs.

Development probe only: the supplied tabs label their paired recordings. Any
score on these same songs is in-sample adaptation, not held-out generalization.
Each --pair takes PRED_JSONL TAB_TG MONO_16K_WAV PITCH_SHIFT SCORE_TO_AUDIO_OFFSET.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np
import soundfile as sf
from scipy.signal import stft
from sklearn.ensemble import HistGradientBoostingClassifier
TOOLS=Path(__file__).resolve().parent;sys.path.insert(0,str(TOOLS))
from contextual_string_probe import feature_rows,probability_costs,read_predicted_jsonl  # noqa:E402
from user_tab_context_adapt import tg_events,sha256  # noqa:E402

SR=16000;NFFT=2048;HOP=256

def audio_spectrum(path:Path):
    x,sr=sf.read(path,dtype='float32')
    if x.ndim==2:x=x.mean(axis=1)
    if sr!=SR:raise ValueError(f'{path}: expected mono {SR}Hz WAV, got {sr}Hz')
    _,times,z=stft(x,fs=sr,nperseg=NFFT,noverlap=NFFT-HOP,boundary='zeros',padded=True)
    return times,np.abs(z).astype(np.float32)

def timbre_features(events,audio_path:Path,offset:float):
    times,mag=audio_spectrum(audio_path); df=SR/NFFT
    out=[]
    # Context features are intentionally separate from the timbre spectrum.
    for start,end,pitch,_string in events:
        center=max(0.0,float(start)+offset)
        f0=440.0*2**((int(pitch)-69)/12)
        segments=[(.00,.10),(.06,.20),(.15,.35)]
        feat=[]
        for lo,hi in segments:
            idx=np.where((times>=center+lo)&(times<=center+hi))[0]
            if not len(idx):idx=np.array([int(np.argmin(abs(times-center-.08)))])
            block=mag[:,idx]
            mean=block.mean(axis=1)
            total=float(np.linalg.norm(mean)+1e-9)
            harmonic=[]
            for k in range(1,9):
                freq=f0*k
                if freq>=SR/2:
                    harmonic.append(0.0);continue
                b=int(round(freq/df));a=max(0,b-1);z=min(len(mean),b+2)
                harmonic.append(float(np.max(mean[a:z])))
            h=np.asarray(harmonic,dtype=np.float64)
            norm=float(h.sum()+1e-9)
            feat.extend([float(np.log1p(total)),float(h[0]/(norm+1e-9)),
                         float(np.max(h)/(norm+1e-9)),float(np.sum(h[:4])/(norm+1e-9)),
                         float(np.sum(h[4:])/(norm+1e-9)),float(np.argmax(h)+1)])
            feat.extend((h/(norm+1e-9)).tolist())
            # Spectral brightness and entropy are useful when a note is masked.
            weights=mean/(mean.sum()+1e-9)
            centroid=float(np.sum(weights*np.arange(len(mean))*df))
            entropy=float(-np.sum(weights*np.log(weights+1e-12)))
            feat.extend([centroid,entropy])
        out.append(feat)
    return np.asarray(out,dtype=np.float32)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pair',nargs=5,action='append',metavar=('PRED_JSONL','TAB_TG','MONO_16K_WAV','PITCH_SHIFT','OFFSET'),required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--max-iter',type=int,default=350);ap.add_argument('--max-leaf-nodes',type=int,default=31)
    ap.add_argument('--learning-rate',type=float,default=.05);ap.add_argument('--l2',type=float,default=1.0)
    args=ap.parse_args()
    tx=[];ty=[];train_records=[];test_pairs=[]
    for i,(pred_s,tab_s,wav_s,shift_s,offset_s) in enumerate(args.pair,1):
        pred,tab,wav=Path(pred_s),Path(tab_s),Path(wav_s);shift=int(shift_s);offset=float(offset_s)
        ref,title=tg_events(tab,shift)
        context,labels=feature_rows(ref)
        timbre=timbre_features(ref,wav,offset)
        matrix=np.concatenate([np.asarray(context,dtype=np.float32),timbre],axis=1)
        tx.append(matrix);ty.extend(labels)
        test_events=read_predicted_jsonl(pred)
        pred_context,_=feature_rows(test_events)
        pred_timbre=timbre_features(test_events,wav,0.0)
        test_matrix=np.concatenate([np.asarray(pred_context,dtype=np.float32),pred_timbre],axis=1)
        test_pairs.append((pred,tab,wav,shift,offset,test_events,test_matrix,title))
        train_records.append({'tab':str(tab),'audio':str(wav),'title':title,'pitch_shift':shift,'score_to_audio_offset':offset,'reference_notes':len(ref),'sha256_tab':sha256(tab),'sha256_audio':sha256(wav)})
    x=np.concatenate(tx,axis=0);y=np.asarray(ty,dtype=np.int8)
    clf=HistGradientBoostingClassifier(max_iter=args.max_iter,learning_rate=args.learning_rate,max_leaf_nodes=args.max_leaf_nodes,l2_regularization=args.l2,random_state=0)
    clf.fit(x,y);classes=clf.classes_.astype(int)
    train_accuracy=float(np.mean(clf.predict(x)==y))
    args.out.mkdir(parents=True,exist_ok=True);costdir=args.out/'costs';costdir.mkdir(exist_ok=True);pred_dir=args.out/'predicted';pred_dir.mkdir(exist_ok=True)
    manifest=[];entry_records=[]
    for i,(pred,tab,wav,shift,offset,events,matrix,title) in enumerate(test_pairs,1):
        raw=clf.predict_proba(matrix) if len(matrix) else np.empty((0,len(classes)))
        probs=np.full((len(matrix),6),1e-9,dtype=np.float64)
        for j,c in enumerate(classes):probs[:,int(c)]=raw[:,j]
        notes=[{'start':e[0],'end':e[1],'midi':e[2],'costs':probability_costs(prob,e[2])} for e,prob in zip(events,probs)]
        (costdir/f'n{i}.json').write_text(json.dumps({'transcript':f'n{i}.jsonl','notes':notes},separators=(',',':'))+'\n')
        (pred_dir/f'n{i}.jsonl').write_bytes(pred.read_bytes())
        duration=max((e[1] for e in events),default=0)
        manifest.append({'annotation':str(tab.resolve()),'ir':str((args.out/f'REPLACE_{i}.json').resolve()),'duration':duration})
        entry_records.append({'entry':i,'title':title,'transcript_notes':len(events),'pitch_shift':shift,'score_to_audio_offset':offset,'sha256_transcript':sha256(pred)})
    (args.out/'manifest-template.json').write_text(json.dumps(manifest,indent=2)+'\n')
    record={'model':f'HistGradientBoostingClassifier(max_iter={args.max_iter}, learning_rate={args.learning_rate}, max_leaf_nodes={args.max_leaf_nodes}, l2_regularization={args.l2}, random_state=0)','features':'54 phrase-context features plus multi-window harmonic spectrum, brightness, entropy','training_task':'user-tab string labels from paired audio and score; development only','training_notes':int(len(y)),'training_accuracy_in_sample':train_accuracy,'class_counts':{str(i):int(np.count_nonzero(y==i)) for i in range(6)},'sources':train_records,'prediction_sets':entry_records,'cost_directory':str(costdir),'predicted_transcripts':str(pred_dir)}
    (args.out/'adaptation-record.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'training_notes':len(y),'in_sample_string_accuracy':round(train_accuracy,4),'predicted_sets':entry_records,'out':str(args.out)},indent=2))
if __name__=='__main__':main()

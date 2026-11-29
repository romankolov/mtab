#!/usr/bin/env python3
"""Fit a user-tab contextual string prior and emit per-note costs.

Research/development utility. It trains from supplied TuxGuitar .tg references
and emits costs for predicted MIDI-note JSONL files. If a recording is also used
to fit this prior, its tab score is development evidence, not an independent
held-out benchmark.

Usage: user_tab_context_adapt.py --pair NOTES.jsonl TAB.tg PITCH_SHIFT ... --out DIR
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

TOOLS=Path(__file__).resolve().parent
sys.path.insert(0,str(TOOLS))
from contextual_string_probe import feature_rows, probability_costs, read_predicted_jsonl  # noqa:E402
TICKS_PER_QUARTER=2_882_880

def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def tg_events(path:Path,pitch_shift:int):
    root=ET.fromstring(ZipFile(path).read('content.xml'))
    song=root.find('TGSong'); headers=song.findall('TGMeasureHeader')
    tracks=song.findall('TGTrack')
    if len(tracks)!=1: raise ValueError(f'{path}: expected one guitar track, got {len(tracks)}')
    track=tracks[0]; opens=[int(x.text) for x in track.findall('TGString')]
    if len(opens)!=6: raise ValueError(f'{path}: expected six strings')
    measures=track.findall('TGMeasure')
    if len(measures)!=len(headers): raise ValueError(f'{path}: header/measure count mismatch')
    qstarts=[];q=0.0
    for head,measure in zip(headers,measures):
        qstarts.append(q)
        ts=head.find('timeSignature')
        q+=int(ts.get('numerator'))*4/int(ts.get('denominator'))
    tempo_segments=[]; seconds=0.0
    for i,head in enumerate(headers):
        bpm=float(head.findtext('tempo','120'))
        q0=qstarts[i]
        if not tempo_segments or bpm!=tempo_segments[-1][1]:
            if tempo_segments:
                old_q,old_bpm,old_sec=tempo_segments[-1]
                seconds=old_sec+(q0-old_q)*60/old_bpm
            else: seconds=0.0
            tempo_segments.append((q0,bpm,seconds))
    events=[]
    for mi,(head,measure) in enumerate(zip(headers,measures)):
        for beat in measure.findall('TGBeat'):
            ps=beat.findtext('preciseStart')
            if ps is None: continue
            beat_q=float(ps)/TICKS_PER_QUARTER
            seg=max((x for x in tempo_segments if x[0]<=beat_q),key=lambda x:x[0])
            start=seg[2]+(beat_q-seg[0])*60/seg[1]
            dur_el=beat.find('voice/duration')
            dur_q=0.25
            if dur_el is not None:
                value=int(dur_el.get('value','16'))
                dur_q=4/value*(1.5 if dur_el.get('dotted')=='dotted' else 1.0)
                div=beat.find('voice/divisionType')
                if div is not None:
                    dur_q*=int(div.get('times','1'))/int(div.get('enters','1'))
            end=start+dur_q*60/seg[1]
            for note in beat.findall('.//note'):
                s=int(note.get('string'));fret=int(note.get('value'))
                if not 1<=s<=6: continue
                events.append((start,end,opens[s-1]+fret+pitch_shift,6-s))
    events.sort(key=lambda x:(x[0],x[1],x[2]))
    return events,song.findtext('name','(untitled)')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pair',nargs=3,action='append',metavar=('PRED_JSONL','TAB_TG','PITCH_SHIFT'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--max-iter',type=int,default=250)
    p.add_argument('--max-leaf-nodes',type=int,default=31)
    p.add_argument('--learning-rate',type=float,default=.08)
    p.add_argument('--l2',type=float,default=1.0)
    args=p.parse_args()
    all_x=[];all_y=[]; source=[]; pairs=[]
    for ix,(pred_s,tab_s,shift_s) in enumerate(args.pair,1):
        pred=Path(pred_s);tab=Path(tab_s);shift=int(shift_s)
        refs,title=tg_events(tab,shift)
        rows,labels=feature_rows(list(refs))
        if not rows: raise ValueError(f'{tab}: no reference notes')
        all_x.extend(rows);all_y.extend(labels);source.append({'tab':str(tab),'title':title,'pitch_shift':shift,'notes':len(labels),'sha256':sha256(tab)})
        events=read_predicted_jsonl(pred)
        pred_rows,_=feature_rows(events)
        matrix=np.asarray(pred_rows,dtype=np.float32)
        if not pred_rows: matrix=np.empty((0,54),dtype=np.float32)
        pairs.append((pred,tab,shift,events,matrix,title))
    x=np.asarray(all_x,dtype=np.float32);y=np.asarray(all_y,dtype=np.int8)
    if args.max_iter<1 or args.max_leaf_nodes<2 or args.learning_rate<=0 or args.l2<0:
        p.error('model parameters must be positive (l2 may be zero)')
    clf=HistGradientBoostingClassifier(max_iter=args.max_iter,learning_rate=args.learning_rate,max_leaf_nodes=args.max_leaf_nodes,l2_regularization=args.l2,random_state=0)
    clf.fit(x,y);classes=clf.classes_.astype(int)
    args.out.mkdir(parents=True,exist_ok=True)
    costdir=args.out/'costs';costdir.mkdir(exist_ok=True)
    pred_dir=args.out/'predicted';pred_dir.mkdir(exist_ok=True)
    manifest=[];records=[]
    for i,(pred,tab,shift,events,matrix,title) in enumerate(pairs,1):
        raw=clf.predict_proba(matrix) if len(matrix) else np.empty((0,len(classes)))
        probs=np.full((len(matrix),6),1e-9,dtype=np.float64)
        for j,c in enumerate(classes):probs[:,int(c)]=raw[:,j]
        note_costs=[]
        for event,prob in zip(events,probs):
            note_costs.append({'start':event[0],'end':event[1],'midi':event[2],'costs':probability_costs(prob,event[2])})
        outcost=costdir/f'n{i}.json'
        outcost.write_text(json.dumps({'transcript':f'n{i}.jsonl','notes':note_costs},separators=(',',':'))+'\n')
        outpred=pred_dir/f'n{i}.jsonl';outpred.write_bytes(pred.read_bytes())
        audio_duration=max((e[1] for e in events),default=0.0)
        manifest.append({'annotation':str(tab.resolve()),'ir':str((args.out/f'REPLACE_{i}.json').resolve()),'duration':audio_duration})
        records.append({'entry':i,'title':title,'predicted_notes':len(events),'tab_notes':sum(1 for _ in tg_events(tab,shift)[0]),'pitch_shift':shift,'transcript_sha256':sha256(pred),'cost_file':str(outcost)})
    (args.out/'manifest-template.json').write_text(json.dumps(manifest,indent=2)+'\n')
    record={'model':f'HistGradientBoostingClassifier(max_iter={args.max_iter}, learning_rate={args.learning_rate}, max_leaf_nodes={args.max_leaf_nodes}, l2_regularization={args.l2}, random_state=0)','training_task':'user-supplied tab string labels from pitch/time context; development only','training_notes':int(len(y)),'class_counts':{str(i):int(np.count_nonzero(y==i)) for i in range(6)},'tab_sources':source,'predicted_sets':records,'cost_directory':str(costdir),'transcript_directory':str(pred_dir),'manifest_template':str(args.out/'manifest-template.json')}
    (args.out/'adaptation-record.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'training_notes':int(len(y)),'class_counts':record['class_counts'],'entries':records,'out':str(args.out)},indent=2))
if __name__=='__main__':main()

"""Consume Trigger events and apply the scoped local published adapter."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from openmle_tta.online_ledger import ForecastLedger
from openmle_tta.online_tta import apply_active,handle_trigger


def normalize_event(record):
    """Accept a simple event or the existing ts_tta_stage trigger envelope."""
    if 'trigger_state' in record:
        state=record['trigger_state'];event=record.get('event',{})
        return {'event_id':str(event.get('event_id',state.get('event_id',''))),
                'cutoff_time':event.get('cutoff_time'), 'trigger':state.get('should_search')}
    return record


def process_decision(engine,record,*,cutoff_time,event_id,ledger,registry_dir,engine_kwargs=None,**kwargs):
    """Bridge a revealed FeedbackRecord from StreamingTriggerEngine to Evo.

    cutoff_time is the time feedback was available to the caller, not the
    target observation timestamp; the latter can precede label arrival.
    """
    decision=engine.observe_and_infer(record,**(engine_kwargs or {}))
    result=handle_trigger(ledger,{'event_id':str(event_id),'cutoff_time':str(cutoff_time),
        'trigger':bool(decision.trigger),'probability':float(decision.probability)},registry_dir,**kwargs)
    return decision,result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    events=sub.add_parser('events',help='Process JSONL events; use - to continue reading stdin')
    events.add_argument('--ledger',type=Path,required=True);events.add_argument('--registry',type=Path,required=True)
    events.add_argument('--events',default='-');events.add_argument('--max-seconds',type=int,default=1200)
    events.add_argument('--feedback-windows',type=int,default=7);events.add_argument('--history-windows',type=int,default=56)
    events.add_argument('--min-history',type=int,default=1);events.add_argument('--min-relative-gain',type=float,default=0.0)
    events.add_argument('--allow-overlap',action='store_true',help='use latest mature origins, even when horizons overlap')
    predict=sub.add_parser('predict',help='Apply the active adapter to a single issued forecast')
    predict.add_argument('--ledger',type=Path,required=True);predict.add_argument('--registry',type=Path,required=True)
    predict.add_argument('--issue-time',required=True);predict.add_argument('--forecast',type=Path,required=True)
    predict.add_argument('--output',type=Path,required=True);predict.add_argument('--history-windows',type=int,default=56)
    predict.add_argument('--min-history',type=int,default=1)
    args=p.parse_args()
    if args.command=='predict':
        ledger=ForecastLedger.from_npz(args.ledger);forecast=np.load(args.forecast,allow_pickle=False)
        result,info=apply_active(ledger,args.registry,args.issue_time,forecast,history_windows=args.history_windows,
                                 min_history=args.min_history)
        np.save(args.output,result,allow_pickle=False);print(json.dumps(info),flush=True);return
    source=sys.stdin if args.events=='-' else open(args.events,encoding='utf-8')
    try:
        for line in source:
            if not line.strip():continue
            try:
                event=normalize_event(json.loads(line))
                ledger=ForecastLedger.from_npz(args.ledger)
                result=handle_trigger(ledger,event,args.registry,max_seconds=args.max_seconds,
                    feedback_windows=args.feedback_windows,history_windows=args.history_windows,
                    min_history=args.min_history,min_relative_gain=args.min_relative_gain,
                    non_overlapping=not args.allow_overlap)
                print(json.dumps(result,default=str),flush=True)
            except Exception as exc:
                print(json.dumps({'status':'error','error':type(exc).__name__+': '+str(exc)}),flush=True)
    finally:
        if source is not sys.stdin:source.close()

if __name__=='__main__':main()

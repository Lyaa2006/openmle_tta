import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from openmle_tta.online_ledger import ForecastLedger
from openmle_tta.online_protocols import load_protocol
from openmle_tta.online_registry import Registry
from openmle_tta.online_tta import HistoricalTask, handle_trigger, apply_active
from openmle_tta.run_online import normalize_event, process_decision


def make_ledger(horizon=2, count=30):
    origins=np.datetime64('2023-01-01T00','h')+np.arange(count).astype('timedelta64[h]')
    preds=np.ones((count,2,horizon),dtype=np.float32)
    targets=np.zeros_like(preds)
    available=origins+np.timedelta64(horizon,'h')
    return ForecastLedger(preds,targets,origins,available,dataset_id='example',model_id='frozen-v1',
        layout_id='two-series-v1',frequency_seconds=3600,protocol='mae')


class LedgerTests(unittest.TestCase):
    def test_horizon_maturity_and_walk_forward_training(self):
        ledger=make_ledger()
        cases=ledger.cases('2023-01-02T06:00',feedback_windows=7,history_windows=8,min_history=1)
        self.assertEqual([c.index for c in cases],[16,18,20,22,24,26,28])
        for case in cases:
            self.assertTrue(np.all(ledger.label_available_at[case.train_indices]<=ledger.issue_times[case.index]))
            self.assertTrue(np.all(ledger.issue_times[case.train_indices]<ledger.issue_times[case.index]))
        delayed=ledger.label_available_at.copy();delayed[28]=np.datetime64('2023-01-03')
        ledger.label_available_at=delayed
        self.assertNotIn(28,[c.index for c in ledger.cases('2023-01-02T06:00',feedback_windows=7)])

    def test_reject_impossible_availability(self):
        ledger=make_ledger()
        bad=ledger.label_available_at.copy();bad[0]=ledger.issue_times[0]
        with self.assertRaises(ValueError):
            ForecastLedger(ledger.predictions,ledger.targets,ledger.issue_times,bad,dataset_id='x',model_id='m',
                layout_id='v1',frequency_seconds=3600,protocol='mae')

    def test_non_day_horizon_and_insufficient_history(self):
        ledger=make_ledger(horizon=7,count=100)
        cases=ledger.cases('2023-01-05T04:00',feedback_windows=7,history_windows=8)
        self.assertEqual(len(cases),7)
        self.assertTrue(all(ledger.window_end[a.index]<=ledger.issue_times[b.index] for a,b in zip(cases,cases[1:])))
        with self.assertRaises(ValueError):ledger.cases('2023-01-01T03:00')

    def test_missing_targets_are_not_passed_as_training_labels(self):
        ledger=make_ledger();ledger.valid_mask[0,0,0]=False
        _,y=ledger.training(np.array([0,1]));self.assertTrue(np.isnan(y[0,0,0]))

    def test_ledger_npz_roundtrip(self):
        ledger=make_ledger()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'ledger.npz'
            np.savez(path,predictions=ledger.predictions,targets=ledger.targets,issue_times=ledger.issue_times,
                label_available_at=ledger.label_available_at,valid_mask=ledger.valid_mask,
                metadata=json.dumps({'dataset_id':'example','model_id':'frozen-v1','layout_id':'two-series-v1',
                                     'frequency_seconds':3600,'protocol':'mae'}))
            other=ForecastLedger.from_npz(path)
            self.assertEqual(other.horizon,2);self.assertEqual(other.model_id,'frozen-v1')

    def test_mask_and_dataset_metrics(self):
        p=np.array([[[1.,2.,4.]]]);y=np.array([[[0.,1.,6.]]]);m=np.ones_like(y,dtype=bool)
        r=load_protocol('traffic').score(p,y,m)
        self.assertAlmostEqual(r['mae'],4/3);self.assertAlmostEqual(r['mape_percent'],(1+2/6)*50)
        m[...,2]=False;self.assertAlmostEqual(load_protocol('mae').score(p,y,m)['mae'],1)

    def test_eia_scale_and_air_pollutants(self):
        p=np.array([[[2.,6.],[4.,8.]]]);y=np.array([[[0.,2.],[2.,4.]]]);mask=np.ones_like(y,dtype=bool)
        r=load_protocol('eia930',{'train_std':[2.,4.],'seasonal_scale':[1.,2.]}).score(p,y,mask)
        self.assertAlmostEqual(r['nmae_train_std'],1.125)
        air_p=np.zeros((1,1,6,2));air_y=np.ones_like(air_p);air_mask=np.ones_like(air_p,dtype=bool)
        air_mask[:,:,0,:]=False
        r=load_protocol('airquality').score(air_p,air_y,air_mask)
        self.assertEqual(r['count'],10);self.assertIsNone(r['per_pollutant']['pm25'])
        self.assertAlmostEqual(r['mape'],1/1.1)


class FakeResult:
    def __init__(self,**kwargs):self.__dict__.update(kwargs)


class WorkflowTests(unittest.TestCase):
    def test_trigger_publish_idempotency_and_apply(self):
        ledger=make_ledger();event={'event_id':'one','cutoff_time':'2023-01-02T06:00:00','trigger':True}
        api={'config_logger':lambda _:None,'TASK_DESCRIPTION':'task','EXECUTION_OUTPUT':'exec',
             'VALIDATION_FITNESS':'fitness','AUX_EVAL_INFO':'aux','ExecutionResult':FakeResult}
        seen=[]
        def fake_sandbox(task,code,*,base,history,full_history,tag):
            with np.load(task.data_dir/'train.npz') as z:
                seen.append(z['base'].copy())
            return (np.zeros_like(base) if code=='better' else np.asarray(base)), 'ok',.01,0,False
        class Solver:
            def __init__(self,out):self.out=out
            def __call__(self,task,state):
                _,feedback=task.step_task(state,'better')
                path=self.out/'checkpoint/journal.jsonl';path.parent.mkdir(parents=True)
                path.write_text(json.dumps({'metric':feedback['fitness'],'metric_info':feedback['aux'],
                    'code':'better','is_buggy':False})+'\n')
                return state,'better',None
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{'DEEPSEEK_API_KEY':'dummy'}), \
             patch('openmle_tta.online_tta.base.imports_from_clean_source',return_value=api), \
             patch('openmle_tta.online_tta.base.make_solver',side_effect=lambda api,info,out,max_seconds:(Solver(out),None)), \
             patch('openmle_tta.online_tta.seed_solver') as seed, \
             patch.object(HistoricalTask,'_sandbox',fake_sandbox):
            result=handle_trigger(ledger,event,tmp,max_seconds=30)
            self.assertEqual(result['status'],'published');self.assertEqual(result['candidate_mae'],0)
            self.assertEqual(len(seen),14)
            same=handle_trigger(ledger,event,tmp,max_seconds=30);self.assertEqual(result,same);self.assertEqual(len(seen),14)
            registry=Registry(tmp,ledger);self.assertEqual(registry.active()[1],'better')
            second=handle_trigger(ledger,{'event_id':'two','cutoff_time':'2023-01-03T00:00:00','trigger':True},tmp,max_seconds=30)
            self.assertEqual(second['status'],'unchanged')
            from openmle_tta.evo_adapter import BASELINE_CODE
            self.assertEqual(seed.call_args.args[2],BASELINE_CODE)
            with patch('openmle_tta.online_tta.execute',return_value=(np.zeros((1,2,2)),'ok',.01,0,False)):
                out,info=apply_active(ledger,tmp,'2099-01-01T00:00:00',np.ones((1,2,2)))
            self.assertEqual(info['status'],'adapted');self.assertEqual(out.sum(),0)
            with self.assertRaises(ValueError):apply_active(ledger,tmp,'2023-01-01T00:00:00',np.ones((1,2,2)))

    def test_false_trigger_does_not_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=handle_trigger(make_ledger(),{'trigger':False},tmp)
            self.assertEqual(r['status'],'waiting')

    def test_existing_trigger_envelope_and_engine_bridge(self):
        event=normalize_event({'event':{'event_id':'3','cutoff_time':'2023-01-02'},'trigger_state':{'should_search':False}})
        self.assertEqual(event['event_id'],'3');self.assertFalse(event['trigger'])
        class Decision:trigger=False;probability=.1
        class Engine:
            def observe_and_infer(self,record):return Decision()
        with tempfile.TemporaryDirectory() as tmp:
            decision,result=process_decision(Engine(),object(),cutoff_time='2023-01-02',event_id='x',
                ledger=make_ledger(),registry_dir=tmp)
            self.assertFalse(decision.trigger);self.assertEqual(result['status'],'waiting')


if __name__=='__main__':unittest.main()

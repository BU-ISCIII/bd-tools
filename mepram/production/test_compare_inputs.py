"""Cohort-aware comparisons and portable input transformation regressions."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from .compare_results import compare
from .evaluate_targets import digest
from .input_adapter import InputAdapter, numeric_rules, recode_numeric, write_adapter
from .clinical_inputs import clinical_frame


class ComparisonTests(unittest.TestCase):
    def selection(self, root, score, rows):
        root.mkdir()
        stage=root/'stage';stage.mkdir()
        summary=stage/'summary.json';summary.write_text(json.dumps({'threshold':.5,'metrics':{'average_precision':score}}))
        pd.DataFrame(rows,columns=['person_id','true','predicted']).to_csv(stage/'predictions.csv',index=False)
        index=root/'index.json';index.write_text(json.dumps({'targets':[dict(role='sepsis',status='selected',
            result={'selected':dict(target='sepsis',stage_dir=str(stage),summary_sha256=digest(summary),
                                    holdout_metrics={'average_precision':score},n_api_inputs=5)})]}))
        return index

    def test_metric_losses_and_mismatched_cohorts(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            original=self.selection(root/'original',.9,[(1,0,0),(2,1,1)])
            reduced=self.selection(root/'reduced',.8,[(2,1,0),(1,0,0)])
            result=compare(original,reduced,root/'comparison')
            ap=result['metrics'][0]
            self.assertAlmostEqual(ap['delta'],-.1);self.assertAlmostEqual(ap['loss'],.1)
            self.assertTrue((root/'comparison/comparison.md').is_file())
            pd.DataFrame([(1,0,0),(3,1,1)],columns=['person_id','true','predicted']).to_csv(root/'reduced/stage/predictions.csv',index=False)
            result=compare(original,reduced,root/'comparison')
            self.assertIsNone(result['metrics'][0]['delta'])
            self.assertEqual(result['scopes'][0]['cohort_status'],'different_rows_or_labels')

    def test_missing_production_is_actionable(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(FileNotFoundError,'_02_train_models'):
                compare(Path(temp)/'original',Path(temp)/'missing',Path(temp)/'out')

    def test_comparison_labels_full_feature_and_production_baselines(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            original=self.selection(root/'full_feature',.9,[(1,0,0),(2,1,1)])
            reduced=self.selection(root/'top20_union',.8,[(1,0,0),(2,1,1)])
            result=compare(original,reduced,root/'comparison',
                           baseline_name='04-EVALUATION full-feature selection',
                           production_name='05-PRODUCTION top20_union refit')
            self.assertEqual(result['baseline_name'],'04-EVALUATION full-feature selection')
            self.assertEqual(result['production_name'],'05-PRODUCTION top20_union refit')
            self.assertIn('04-EVALUATION full-feature selection',
                          (root/'comparison/comparison.md').read_text())
            self.assertIn('05-PRODUCTION top20_union refit',
                          (root/'comparison/comparison.md').read_text())


class InputTests(unittest.TestCase):
    def rules(self):
        return dict(numeric_columns=['temperatura'], thresholds={},
                    quartiles={'temperatura':dict(target='temperatura_recoded',lower=0,upper=100,bins=[10,20,30,40,50])})

    def test_numeric_bins_are_frozen_and_batch_independent(self):
        frame=pd.DataFrame({'temperatura':['20 degrees','41 degrees',None,'110']})
        together=recode_numeric(frame,self.rules())
        separate=pd.concat([recode_numeric(frame.iloc[[i]],self.rules()) for i in range(len(frame))])
        pd.testing.assert_frame_equal(together,separate)
        self.assertEqual(together.temperatura_recoded.iloc[0],0)
        self.assertEqual(together.temperatura_recoded.iloc[1],3)
        self.assertTrue(pd.isna(together.temperatura.iloc[3]))

    def test_clinical_history_is_explicit(self):
        rules={'maps':{'organism_codes_map':{'1':'E coli'}},'config':{'FECHA_INFECCION_CORRECTIONS':{}}}
        required=['num_inf_previas','tiempo_ultima','infprev_E_coli_binary']
        frame=pd.DataFrame([dict(fecha_ingreso_urgencias='2026-01-10',microorganism_infec_prev=[1,1],
                                fecha_infeccion=['2026-01-01','2026-01-01'])])
        out=clinical_frame(frame,rules,dict(numeric_columns=[],thresholds={},quartiles={}),required)
        self.assertEqual(out.num_inf_previas.iloc[0],1)
        self.assertEqual(out.tiempo_ultima.iloc[0],9)
        with self.assertRaisesRegex(ValueError,'Missing original history'):
            clinical_frame(frame.drop(columns='fecha_infeccion'),rules,{},required)
        frame['fecha_infeccion']=[[]]
        with self.assertRaisesRegex(ValueError,'equal lengths'):
            clinical_frame(frame,rules,{},required)

    def test_audit_export_omits_patient_specific_config(self):
        logs=[{'metadata':{'config_values':{'SIGNOS_THRESHOLDS':{},'PATIENT_OVERRIDES':{'secret':'value'}}}},
              {'table_name':'tbl_signos','created_variables':[dict(source='temperatura',target='temperatura_recoded',
                how="IQR limits lower=0.0, upper=100.0; pd.qcut; categories: 0: 10.0 to 20.0; 1: 20.0 to 30.0")]}]
        rules=numeric_rules(logs)
        self.assertNotIn('secret',json.dumps(rules))
        self.assertEqual(rules['quartiles']['temperatura']['bins'],[10,20,30])

    def test_exported_predictor_and_fitted_transform(self):
        import joblib
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.ensemble import RandomForestClassifier
        from mepram.modelling.prediction_models import EndpointModel
        from .release import PREDICT
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/'models/test';folder.mkdir(parents=True)
            source=root/'source';source.mkdir();(source/'mepram').symlink_to(Path(__file__).resolve().parents[1],target_is_directory=True)
            frame=pd.DataFrame({'x':[0.,1.,np.nan,3.]})
            pipeline=Pipeline([('preprocess',SimpleImputer()),('model',RandomForestClassifier(n_estimators=3,random_state=0))]).fit(frame,[0,0,1,1])
            model=EndpointModel(pipeline,['x'],['0','1'],['0','1'],.5)
            joblib.dump(model,folder/'model.joblib')
            (folder/'model_metadata.json').write_text(json.dumps({'input_features':['x'],'classes':['0','1']}))
            sample=root/'sample.csv';frame.to_csv(sample,index=False)
            write_adapter(root,[{'target':'test'}],{},sample)
            (root/'release.json').write_text(json.dumps({'targets':['test']}))
            (root/'predict.py').write_text(PREDICT)
            subprocess.run([sys.executable,'-I',str(root/'predict.py'),'test',str(sample),str(root/'prediction.json')],check=True)
            actual=json.loads((root/'prediction.json').read_text())
            np.testing.assert_allclose(actual['probabilities'],model.predict_proba(frame))
            adapter=InputAdapter(root,'test')
            np.testing.assert_allclose(adapter.transform(frame),pipeline[:-1].transform(frame))
            with self.assertRaisesRegex(ValueError,'Missing derived inputs'):
                adapter.prepare(pd.DataFrame({'y':[1]}))


if __name__ == '__main__':
    unittest.main()

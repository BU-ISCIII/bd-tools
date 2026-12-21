"""Regression checks for restricted input preparation and shared-gate refitting."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from .refit_union import prepare, checked_plan, restricted_predictors, training_args, train
from .evaluate_targets import digest


class UnionTests(unittest.TestCase):
    def fixture(self, root):
        database = root/'source.csv'
        database.write_text('person_id,sample_weight,sepsis,gate,etiology,resistance,foco,a,derived,unsafe,unknown\n'
                            '001,1,0,1,0,1,pulmonar,2,3,4,5\n')
        config = dict(data=dict(path=str(database), weight_column='sample_weight',
                                id_variables=['person_id'], target_like_columns=['sepsis', 'gate', 'etiology', 'resistance']),
                      split=dict(group_column='person_id', random_state=42, test_size=.35, cv_splits=3),
                      targets=[dict(name=n) for n in ('sepsis','gate','etiology','resistance')],
                      row_filters={'cohort_filters': [dict(column='foco', enabled=True)]})
        source_config=root/'config.yml'; source_config.write_text(yaml.safe_dump(config))
        roles=('sepsis','gate','etiology_subtype','resistance_subtype')
        entries=[]
        for role, target in zip(roles, ('sepsis','gate','etiology','resistance')):
            stage=root/role; stage.mkdir()
            contract=dict(target={'name':target}, input_features=['a','derived','unsafe','unknown','foco'],
                          split=config['split'], fitted_model_params={'n_estimators':5})
            provenance=dict(selection={'target':target, 'model':'random_forest'},
                            data_sha256=digest(database), benchmark_config_sha256=digest(source_config))
            (stage/'resolved_contract.json').write_text(json.dumps(contract))
            (stage/'benchmark_provenance.json').write_text(json.dumps(provenance))
            (stage/'summary.json').write_text(json.dumps({'threshold_strategy':'positive_recall_0.800'}))
            row=dict(stage_dir=str(stage), contract_sha256=digest(stage/'resolved_contract.json'),
                     provenance_sha256=digest(stage/'benchmark_provenance.json'), summary_sha256=digest(stage/'summary.json'))
            entries.append(dict(role=role,status='selected',result={'selected':row}))
        selections=root/'selections.json'
        selections.write_text(json.dumps(dict(targets=entries,staged_selection={
            a:dict(training_cohort='true_gate_positive',negative_label='0') for a in ('etiology','resistance')})))
        candidates=root/'candidates.json'
        candidates.write_text(json.dumps(dict(selections_sha256=digest(selections),
            models=[dict(role=r,status='ranked',top_features={'20':['a']}) for r in roles],
            unions={'20':{'union':['a'],'provisional':False}})))
        mapping=root/'map.json'; mapping.write_text(json.dumps({'transformed_to_original':{
            'a':['a'],'derived':['a'],'unsafe':['a','outside'],'foco':['foco']}}))
        return dict(selections=selections,candidates=candidates,feature_map=mapping,
                    source_config=source_config,database=database,output=root/'experiment')

    def test_filters_complete_dependencies_preserves_support_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=self.fixture(Path(tmp)); original=args['database'].read_bytes()
            plan=prepare(**args)
            self.assertEqual(plan['predictors'],['a','derived'])
            with (args['output']/'input.csv').open() as stream:
                row=next(csv.DictReader(stream))
            self.assertEqual(row['person_id'],'001')
            self.assertIn('foco',row); self.assertIn('sepsis',row)
            self.assertNotIn('unsafe',row); self.assertNotIn('unknown',row)
            config=yaml.safe_load((args['output']/'benchmark_config.yml').read_text())
            self.assertIn('foco',config['data']['feature_exclude_columns'])
            self.assertEqual(args['database'].read_bytes(),original)
            manifest=yaml.safe_load((args['output']/'selected_runs.yml').read_text())
            for run in manifest['runs'].values():
                self.assertEqual(run['model_params'],{'n_estimators':5})
                self.assertEqual(run['training_overrides']['feature_selection'],'shap_rfecv')
                self.assertIsNone(run['training_overrides']['max_features'])
            checked_plan(args['output'])
            self.assertEqual(prepare(**args), plan)
            with (args['output']/'input.csv').open('a') as stream: stream.write('\n')
            with self.assertRaisesRegex(ValueError,'changed'): checked_plan(args['output'])
            with self.assertRaisesRegex(ValueError,'changed'): prepare(**args)

    def test_reuse_preserves_trained_outputs_and_rejects_changed_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp)); prepare(**args)
            trained = args['output'] / 'runs'
            trained.mkdir(); (trained / 'model.joblib').write_bytes(b'existing model')
            before = {p: (p.read_bytes(), p.stat().st_mtime_ns)
                      for p in args['output'].rglob('*') if p.is_file()}
            prepare(**args)
            self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before})
            candidates = json.loads(args['candidates'].read_text())
            candidates['unions']['10'] = candidates['unions']['20']
            for model in candidates['models']:
                model['top_features']['10'] = model['top_features']['20']
            args['candidates'].write_text(json.dumps(candidates))
            with self.assertRaisesRegex(ValueError, 'does not match'):
                prepare(**args, budget=10)

    def test_empty_directory_allowed_but_partial_preparation_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp)); args['output'].mkdir()
            prepare(**args)
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp)); args['output'].mkdir()
            artifact = args['output'] / 'input.csv'; artifact.write_text('partial')
            with self.assertRaisesRegex(FileExistsError, 'Incomplete'):
                prepare(**args)
            self.assertEqual(artifact.read_text(), 'partial')

    def test_stale_candidates_fail_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=self.fixture(Path(tmp))
            args['selections'].write_text(args['selections'].read_text()+'\n')
            with self.assertRaisesRegex(ValueError,'stale'): prepare(**args)
            self.assertFalse(args['output'].exists())

    def test_hpc_job_creation_uses_fresh_experiment_without_fitting_or_submission(self):
        import subprocess
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp)); prepare(**args)
            with patch('subprocess.run') as submit:
                script = train(args['output'], dry_run=True)
                submit.assert_not_called()
            body = script.read_text()
            self.assertIn('singularity exec', body)
            self.assertIn('--partition=long_idx', body)
            self.assertIn(str(args['output']) + ' --execute', body)
            self.assertIn(str(args['output']) + '/logs/', body)
            self.assertFalse((args['output'] / 'runs').exists())
            subprocess.run(['bash', '-n', str(script)], check=True)
            with self.assertRaisesRegex(FileExistsError, 'job has already'):
                train(args['output'], dry_run=True)

    def test_allowed_cohort_predictor_is_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=self.fixture(Path(tmp)); candidates=json.loads(args['candidates'].read_text())
            for m in candidates['models']: m['top_features']['20'].append('foco')
            candidates['unions']['20']['union'].append('foco')
            args['candidates'].write_text(json.dumps(candidates))
            plan=prepare(**args)
            self.assertIn('foco',plan['predictors'])
            config=yaml.safe_load((args['output']/'benchmark_config.yml').read_text())
            self.assertNotIn('foco',config['data']['feature_exclude_columns'])

    def test_thresholds_and_fixed_hyperparameters_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=self.fixture(Path(tmp));plan=prepare(**args)
            options=training_args(args['output'],plan,'etiology_subtype')
            self.assertFalse(options.skip_optuna)
            self.assertFalse(options.skip_rfecv)
            self.assertEqual(options.binary_trials, 1000)
            self.assertIn('optuna.db', options.optuna_storage)
            self.assertEqual(options.l2_etiology_min_recall,.8)
            self.assertEqual(options.benchmark_gate_stage,'gate')
            self.assertEqual(options.test_size,.35)


class SharedGateTests(unittest.TestCase):
    def test_one_gate_is_reused_with_identical_artifacts(self):
        import numpy as np
        import pandas as pd
        from unittest.mock import patch
        from mepram.modelling import modelling as workflow
        from mepram.modelling.cli import build_arg_parser
        from mepram.production.staged_selection import routing_signature
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            config=yaml.safe_load((Path(__file__).parents[1]/'preprocess/config/ml_benchmark.yml').read_text())
            size=80; rng=np.random.default_rng(42)
            database=root/'input.csv'
            pd.DataFrame({'person_id':range(size),'sample_weight':np.ones(size),
                          'foco':['pulmonar']*size,'gate':np.tile([0,1],size//2),
                          'endpoint':np.tile([0,0,1,1],size//4),'x':rng.normal(size=size)}).to_csv(database,index=False)
            config['data']['path']=str(database)
            config['data']['target_like_columns']+=['gate','endpoint']
            config['targets']=[{'name':n,'type':'binary'} for n in ('gate','endpoint')]
            config['feature_views']=[{'name':'test_view','include_patterns':['x']}]
            config['feature_selection']['cache_enabled']=False
            path=root/'config.yml';path.write_text(yaml.safe_dump(config))
            runs={}
            for role in ('gate','endpoint'):
                runs[role]=dict(target=role,task_type='binary',model='random_forest',
                    feature_policy='tree_default',feature_view='test_view',feature_set='all_features',
                    missing_data_policy='knn10_drop50',model_params={'n_estimators':5,'max_depth':2},
                    training_overrides={'feature_selection':'shap_rfecv', 'max_features':None,
                                        'min_features_to_select':1, 'original_feature_map':{'x':['x']}},
                    job_slug=role+'__random_forest__test_view__all_features__knn10_drop50')
            manifest=root/'manifest.yml';manifest.write_text(yaml.safe_dump(dict(version=1,
                training_mode='benchmark_modelling',benchmark_config=str(path),benchmark_config_sha256=digest(path),runs=runs)))
            args=build_arg_parser().parse_args(['--benchmark-training','--benchmark-runs',str(manifest),
                '--benchmark-stage','endpoint','--benchmark-gate-stage','gate','--benchmark-gate-negative-label','0',
                '--benchmark-stage2-cohort','true_gate_positive','--database-file',str(database),
                '--output-dir',str(root/'first'),'--binary-trials','1','--cv-splits','2',
                '--optuna-storage','sqlite:///'+str(root/'optuna.db'),'--skip-shap-values'])
            gate=workflow.train_benchmark_staged(args)
            first=args.output_dir/'stage1';args=copy.copy(args);args.output_dir=root/'second'
            original=workflow.train_benchmark_endpoint
            with patch.object(workflow,'train_benchmark_endpoint',wraps=original) as fit:
                workflow.train_benchmark_staged(args,shared_gate=(gate,first))
                self.assertEqual(fit.call_count,1)
            one=first/'target_gate';two=args.output_dir/'stage1/target_gate'
            self.assertEqual(digest(one/'model.joblib'),digest(two/'model.joblib'))
            self.assertEqual(routing_signature(one),routing_signature(two))
            self.assertTrue((args.output_dir/'cascade_predictions.csv').is_file())
            self.assertTrue((root/'optuna.db').is_file())
            contract=json.loads((one/'resolved_contract.json').read_text())
            self.assertEqual(contract['actual_selector'],'shap_rfecv')
            self.assertFalse(pd.read_csv(one/'rfecv_history.csv').empty)


if __name__ == '__main__':
    unittest.main()

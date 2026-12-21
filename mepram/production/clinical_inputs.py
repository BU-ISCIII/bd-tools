"""Flat original-field records to analytical predictors for the restricted union.

Repeated source fields use JSON arrays in CSV cells or native arrays in JSON.
Empty arrays mean a confirmed empty history; missing histories are rejected.
"""
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from .input_adapter import recode_numeric

SCALARS = ('edad','sexo','paciente_residencia','indice_de_charlson','situacion_funcional_basal',
           'hospit_ano_previo','foco','respiracion','snc_glasgow','cardiovascular','bilirrubina',
           'plaquetas','creatinina','lactato_serico','proteina_c_reactiva','estado_mental_alterado',
           'temperatura','frec_cardiaca','frec_respiratoria','tension_arterial','saturacion_o2')
GROUPS = {'symptoms': ('sintoma','duracion_sintoma'),
          'infections': ('microorganism_infec_prev','fecha_infeccion'),
          'antibiotics': ('antimicrobiano_previo','fecha_administracion_antib','dias_trat_antimicrobiano')}
SAFE_CONFIG = ('SINTOMA_SHORT_DURATION_MAX_DAYS','PRIOR_ANTIBIOTIC_WINDOW_DAYS',
               'FECHA_INFECCION_CORRECTIONS','MICROORGANISM_LABEL_MAP','MICROORGANISM_BROAD_GROUP_MAP',
               'ANTIMICROBIAL_GROUPS')


def lookup(mapping, value, label):
    if pd.isna(value):
        return None
    key = str(value)
    if key in mapping:
        return mapping[key]
    try:
        number = float(key)
        for alternative in (str(number), str(int(number)) if number.is_integer() else key):
            if alternative in mapping:
                return mapping[alternative]
    except ValueError:
        pass
    # Permit decoded domain labels as well as source codes.
    if value in mapping.values():
        return value
    raise ValueError(f'Unknown {label} code/label: {value!r}')


def build_clinical_rules(audit, database, required):
    from mepram.preprocess.preprocess_pipeline import build_reference_maps, feature_name
    logs = json.loads(Path(audit).read_text())
    full_config = next(l['metadata']['config_values'] for l in logs if l.get('metadata',{}).get('config_values'))
    # Read and package reference vocabularies only, not patient tables/overrides.
    with sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro', uri=True) as conn:
        tables = {name: pd.read_sql_query('SELECT * FROM '+name, conn)
                  for name in ('tbl_codes2names','tbl_microorganismos')}
    maps = build_reference_maps(tables, full_config)
    names = ('organism_codes_map','foco_map','symptom_map','antibiotic_code_name_map','antibiotic_name_family_map')
    maps = {name:{str(k):v if pd.notna(v) else None for k,v in maps[name].items()} for name in names}
    # Explicitly retain known unmapped source codes as null, matching training.
    # These are de-identified vocabulary values, never patient/history records.
    with sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro', uri=True) as conn:
        for table, column, mapping in (
            ('tbl_infecciones_previas','microorganism_infec_prev','organism_codes_map'),
            ('tbl_sintomas','sintoma','symptom_map'),
            ('tbl_tratamiento_antibiotico_previo','antimicrobiano_previo','antibiotic_code_name_map')):
            for (code,) in conn.execute('SELECT DISTINCT '+column+' FROM '+table):
                if code is None: continue
                try: lookup(maps[mapping], code, column)
                except ValueError: maps[mapping][str(code)] = None
    config = {name: full_config[name] for name in SAFE_CONFIG}
    outputs = set(SCALARS) | {'hipotermia_hipertermia','taquicardia','taquipnea','hipoxemia','hipotension'}
    outputs |= {name+'_recoded' for name in ('temperatura','frec_cardiaca','frec_respiratoria','tension_arterial','saturacion_o2','proteina_c_reactiva')}
    outputs |= {'sintoma_'+v+'_categorico' for v in maps['symptom_map'].values() if v is not None}
    outputs |= {'infprev_'+feature_name(v)+'_binary' for v in maps['organism_codes_map'].values() if pd.notna(v)}
    outputs |= {'num_inf_previas','tiempo_ultima','prev_betalactamase_inhib','antib_previo_total_veces','antib_previo_total_familias'}
    outputs |= {'antib_previo_'+feature_name(v)+suffix for v in maps['antibiotic_name_family_map'].values()
                for suffix in ('_counts','_binary')}
    if set(required)-outputs:
        raise ValueError('Original-field adapter does not support fitted predictors: '+str(sorted(set(required)-outputs)))
    return dict(config=config, maps=maps, scalar_fields=list(SCALARS),
                repeat_fields={k:list(v) for k,v in GROUPS.items()},
                date_field='fecha_ingreso_urgencias',
                note='One row per admission. Parallel arrays within each history must have equal lengths. '
                     '[] is explicitly no history; null/missing is unknown and is rejected. '
                     'Training-compatible source codes or decoded reference labels are accepted. '
                     'Optional recorded tachycardia/tachypnea/hypoxemia flags are needed to preserve values when raw vital signs are missing.')


def arrays(row, fields):
    result=[]
    for field in fields:
        if field not in row:
            raise ValueError('Missing original history field: '+field)
        value=row[field]
        if isinstance(value,str):
            try: value=json.loads(value)
            except ValueError as exc: raise ValueError('Expected a JSON array in '+field) from exc
        if not isinstance(value,list):
            raise ValueError('Expected explicit array (use [] for no history): '+field)
        result.append(value)
    if len({len(v) for v in result})>1:
        raise ValueError('History arrays must have equal lengths: '+str(fields))
    return zip(*result)


def clinical_frame(frame, rules, numeric, required):
    from mepram.preprocess.preprocess_pipeline import feature_name
    maps, config=rules['maps'],rules['config']
    # Require scalars used directly or for derived numeric flags/categories.
    derived_numeric={'hipotermia_hipertermia':'temperatura','taquicardia':'frec_cardiaca',
                     'taquipnea':'frec_respiratoria','hipoxemia':'saturacion_o2','hipotension':'tension_arterial'}
    scalar_required=(set(required)&set(SCALARS)) | {derived_numeric[c] for c in required if c in derived_numeric}
    scalar_required |= {c.removesuffix('_recoded') for c in required if c.endswith('_recoded')}
    missing=scalar_required-set(frame.columns)
    if missing: raise ValueError('Missing original clinical fields: '+str(sorted(missing)))
    results=[]
    for _,row in frame.iterrows():
        result={name:row[name] for name in scalar_required}
        for name in derived_numeric:
            if name in row: result[name]=row[name]
        if 'foco' in result: result['foco']=lookup(maps['foco_map'],result['foco'],'foco')
        if 'lactato_serico' in result:
            if pd.notna(result['lactato_serico']) and not isinstance(result['lactato_serico'], str):
                raise ValueError('lactato_serico requires the original category text, not a numeric concentration or encoded flag')
            # Exact training recode, including its historical missing -> 1 behavior.
            result['lactato_serico']=0 if result['lactato_serico']=='<= 2 millimole per liter' else 1
        needed_symptoms=[c for c in required if c.startswith('sintoma_')]
        if needed_symptoms:
            durations={c:0. for c in needed_symptoms}; has_mapped_symptom=False
            for code,duration in arrays(row,GROUPS['symptoms']):
                label=lookup(maps['symptom_map'],code,'symptom')
                has_mapped_symptom |= label is not None
                column='sintoma_'+str(label)+'_categorico'
                if column in durations and pd.notna(duration): durations[column]+=float(duration)
            result.update({c:(0 if d==0 else 1 if d<=config['SINTOMA_SHORT_DURATION_MAX_DAYS'] else 2)
                           if has_mapped_symptom else np.nan for c,d in durations.items()})
        infection_columns=[c for c in required if c.startswith('infprev_') or c in ('num_inf_previas','tiempo_ultima')]
        antibiotic_columns=[c for c in required if c.startswith('antib_previo_') or c=='prev_betalactamase_inhib']
        if infection_columns or antibiotic_columns:
            if 'fecha_ingreso_urgencias' not in row or pd.isna(row['fecha_ingreso_urgencias']):
                raise ValueError('Admission date is required for history-derived predictors')
            admission=pd.to_datetime(row['fecha_ingreso_urgencias'],errors='raise')
        if infection_columns:
            result.update({c:0 for c in infection_columns}); dates=[]; has_mapped_organism=False
            for code,date in arrays(row,GROUPS['infections']):
                organism=lookup(maps['organism_codes_map'],code,'previous infection organism')
                if organism is not None:
                    has_mapped_organism=True
                    column='infprev_'+feature_name(organism)+'_binary'
                    if column in result: result[column]=1
                date=config['FECHA_INFECCION_CORRECTIONS'].get(str(date),date)
                date=pd.to_datetime(date,errors='coerce')
                if pd.notna(date): dates.append(date)
            if not has_mapped_organism: dates=[]
            result['num_inf_previas']=len(set(dates))
            result['tiempo_ultima']=(admission-max(dates)).days if dates else 0
        if antibiotic_columns:
            result.update({c:0 for c in antibiotic_columns})
            exposed=[]; beta=False
            for code,date,days in arrays(row,GROUPS['antibiotics']):
                if pd.isna(days) or float(days)<=0: continue
                drug=lookup(maps['antibiotic_code_name_map'],code,'previous antibiotic')
                # Source pipeline computes this flag before filtering dates.
                beta |= drug is not None and 'beta-lactamase inhibitor' in drug
                date=pd.to_datetime(date,errors='coerce')
                if pd.isna(date) or date>admission: continue
                exposed.append((drug,(admission-date).total_seconds()/86400))
            result['prev_betalactamase_inhib']=int(beta) if exposed else 0
            families=set();total=0
            for drug,days in exposed:
                if days>config['PRIOR_ANTIBIOTIC_WINDOW_DAYS'] or drug is None: continue
                if drug!='NEGATIVE': total+=1
                family=maps['antibiotic_name_family_map'].get(drug)
                if family is not None:
                    families.add(family);prefix='antib_previo_'+feature_name(family)
                    result[prefix+'_counts']=result.get(prefix+'_counts',0)+1
                    result[prefix+'_binary']=1
            result['antib_previo_total_veces']=total
            result['antib_previo_total_familias']=len(families)
        results.append(result)
    return recode_numeric(pd.DataFrame(results,index=frame.index),numeric)


def flat_reference(database):
    """Internal validation input; never copy these patient records into a release."""
    keys=['person_id','fecha_ingreso_urgencias']
    scalar_tables=('tbl_paciente','tbl_comorbilidad','tbl_factores_riesgo_bmr','tbl_sepsis','tbl_signos')
    repeat_tables={'symptoms':'tbl_sintomas','infections':'tbl_infecciones_previas',
                   'antibiotics':'tbl_tratamiento_antibiotico_previo'}
    with sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        master=None
        for table in scalar_tables:
            frame=pd.read_sql_query('SELECT * FROM '+table,conn)
            columns=keys+[c for c in frame if c in SCALARS or c in ('taquicardia','taquipnea','hipoxemia','hipotension')]
            frame=frame[columns]
            if frame.duplicated(keys).any(): raise ValueError('Non-unique scalar reference rows: '+table)
            master=frame if master is None else master.merge(frame,on=keys,how='left',validate='one_to_one')
        for group,table in repeat_tables.items():
            fields=list(GROUPS[group]);frame=pd.read_sql_query('SELECT * FROM '+table,conn)
            grouped=frame.groupby(keys,dropna=False)[fields].agg(list).reset_index()
            master=master.merge(grouped,on=keys,how='left',validate='one_to_one')
            for field in fields: master[field]=master[field].map(lambda v:v if isinstance(v,list) else [])
    return master

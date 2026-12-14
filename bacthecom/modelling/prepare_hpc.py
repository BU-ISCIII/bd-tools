"""Generate Slurm scripts from run/config files without ever submitting jobs."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess


def quote(value):
    return shlex.quote(str(value))


def generate(config, hpc_path):
    config = config.resolve()
    hpc_path = hpc_path.resolve()
    root = config.parent
    # Resolve the source project, independently of the analysis folder depth.
    project = Path(__file__).resolve().parents[4]
    cfg = json.loads(config.read_text())
    hpc = json.loads(hpc_path.read_text())
    def run_order(run):
        hospital = run.get('benchmark', {}).get('hospital', run.get('hospital'))
        pooled = isinstance(hospital, list) or str(hospital).casefold() == 'all'
        selection = run.get('benchmark', {}).get('selection', {})
        return (
            0 if pooled else 1,
            str(run.get('target', '')),
            int(selection.get('rank', 0)),
            str(run['name']),
        )

    ordered_runs = sorted(cfg['runs'], key=run_order)
    runs = [run['name'] for run in ordered_runs]
    if not runs or len(set(runs)) != len(runs):
        raise ValueError('Run names must be unique and nonempty')
    for name in runs:
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', name) or name in ('.', '..'):
            raise ValueError(f'Invalid run name: {name}')
    cpus = cfg['training']['n_cpus']
    if not isinstance(cpus, int) or cpus < 1:
        raise ValueError('Invalid CPU count')
    for field in ('job_name', 'partition', 'time', 'memory', 'account', 'qos'):
        if hpc.get(field) and not re.fullmatch(r'[A-Za-z0-9_:.,-]+', hpc[field]):
            raise ValueError(f'Invalid Slurm {field}')
    concurrency = hpc.get('max_parallel_runs')
    if concurrency is not None and (not isinstance(concurrency, int) or concurrency < 1):
        raise ValueError('Invalid max_parallel_runs; use null for no application throttle')
    executor = hpc['executor']
    if executor not in ('python', 'singularity'):
        raise ValueError('executor must be python or singularity')
    for module in hpc.get('modules', []):
        if not re.fullmatch(r'[A-Za-z0-9_./+-]+', module):
            raise ValueError('Invalid environment module')
    setup = '\n'.join('module load ' + quote(m) for m in hpc.get('modules', []))
    environment = hpc.get('environment_script')
    if environment:
        environment = str((root / environment).resolve())
        setup += '\nsource ' + quote(environment)
    common = f'''#!/bin/bash
set -euo pipefail
: "${{SLURM_JOB_ID:?Use _01_run_models.sh to submit training through Slurm}}"
if (( ${{SLURM_CPUS_PER_TASK:-0}} < {cpus} )); then
    echo 'Insufficient allocated CPUs for configured model threads' >&2
    exit 1
fi
cd {quote(root)}
{setup}
export MPLBACKEND=Agg
export PYTHONPATH={quote(project / 'DOC/bd-tools')}"${{PYTHONPATH:+:$PYTHONPATH}}"
export OMP_NUM_THREADS={cpus}
export OPENBLAS_NUM_THREADS={cpus}
export MKL_NUM_THREADS={cpus}
'''
    if executor == 'python':
        launch = f'{quote(hpc["python_bin"])} -m bacthecom.modelling.cli train'
    else:
        image = (root / hpc['container_image']).resolve()
        if not image.is_file():
            raise ValueError(f'Container image missing: {image}')
        launch = f'singularity exec --cleanenv --bind {quote(str(project) + ":" + str(project))} --env PYTHONPATH={quote(project / "DOC/bd-tools")},MPLBACKEND=Agg,OMP_NUM_THREADS={cpus},OPENBLAS_NUM_THREADS={cpus},MKL_NUM_THREADS={cpus} {quote(image)} python3 -m bacthecom.modelling.cli train'
    launcher = common + f'exec {launch} --config {quote(config)} "$@"\n'
    (root / '_run_model.sh').write_text(launcher)
    (root / '_00_validate.sh').write_text(
        '#!/bin/bash\nset -euo pipefail\nexec bash ' + quote(root / '_01_run_models.sh') + ' --validate-only \"$@\"\n')
    (root / 'logs').mkdir(exist_ok=True)
    directives = [f'--job-name={hpc["job_name"]}', f'--chdir={quote(root)}',
                  f'--output={quote(root / "logs/%x_%A_%a.out")}', f'--error={quote(root / "logs/%x_%A_%a.err")}',
                  f'--time={hpc["time"]}', '--ntasks=1', f'--cpus-per-task={cpus}', f'--mem={hpc["memory"]}',
                  f'--array=0-{len(runs)-1}' + (f'%{min(concurrency, len(runs))}' if concurrency is not None else '')]
    for field in ('partition', 'account', 'qos'):
        if hpc.get(field):
            directives.append(f'--{field}={hpc[field]}')
    runs_array = '\n'.join('    ' + quote(run) for run in runs)
    digest = hashlib.sha256(config.read_bytes()).hexdigest()
    hpc_digest = hashlib.sha256(hpc_path.read_bytes()).hexdigest()
    guard = f'''
if [[ "$(sha256sum {quote(config)} | cut -d ' ' -f 1)" != {quote(digest)} || \
      "$(sha256sum {quote(hpc_path)} | cut -d ' ' -f 1)" != {quote(hpc_digest)} ]]; then
    echo 'Training or HPC config changed: rerun bash lablog before submission.' >&2
    exit 1
fi
''' 
    sbatch = '#!/bin/bash\n' + '\n'.join('#SBATCH ' + d for d in directives) + f'''
set -euo pipefail
cd {quote(root)}
{guard}
RUNS=(
{runs_array})
TASK_ID="${{SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}}"
if [[ ! "$TASK_ID" =~ ^[0-9]+$ ]] || (( TASK_ID >= ${{#RUNS[@]}} )); then
    echo 'Invalid Slurm array task index' >&2
    exit 1
fi
if (( ${{SLURM_CPUS_PER_TASK:-0}} < {cpus} )); then
    echo 'Allocated CPUs are below configured model threads' >&2
    exit 1
fi
bash {quote(root / '_run_model.sh')} --validate-only --run "${{RUNS[$TASK_ID]}}"
if [[ "${{1:-}}" == '--validate-only' ]]; then
    exit 0
fi
exec bash {quote(root / '_run_model.sh')} --run "${{RUNS[$TASK_ID]}}"
'''
    (root / 'training.sbatch').write_text(sbatch)
    submit = f'''#!/bin/bash
set -euo pipefail
cd {quote(root)}
mkdir -p logs
command -v sbatch >/dev/null || {{ echo 'sbatch is not available on this host' >&2; exit 1; }}
if (( $# > 1 )) || [[ "${{1:-}}" != '' && "${{1:-}}" != '--validate-only' ]]; then
    echo 'Usage: launcher [--validate-only]' >&2
    exit 1
fi
{guard}
JOB_ID=$(sbatch --parsable training.sbatch "$@")
printf '%s\n' "$JOB_ID" | tee -a submitted_jobs.txt
printf 'Submitted array %s. Logs: %s/logs/\n' "$JOB_ID" "$PWD"
'''
    # Public launchers: validation first, then the complete configured array.
    (root / '_01_run_models.sh').write_text(submit)
    obsolete_plotter = root / '_02_plots.sh'
    if obsolete_plotter.exists():
        obsolete_plotter.unlink()
    (root / '_00_validate.sh').write_text(
        '#!/bin/bash\nset -euo pipefail\nexec bash ' + quote(root / '_01_run_models.sh') + ' --validate-only "$@"\n')
    # Remove obsolete launcher names from workspaces generated by earlier
    # versions; the internal worker remains intentionally separate.
    for filename in ('_00_submit.sh', '_01_run_model.sh'):
        obsolete = root / filename
        if obsolete.is_file() or obsolete.is_symlink():
            obsolete.unlink()
    for filename in ('_00_validate.sh', '_01_run_models.sh', '_run_model.sh', 'training.sbatch'):
        path = root / filename
        path.chmod(path.stat().st_mode | 0o110)
        subprocess.run(['bash', '-n', str(path)], check=True)
    # Keep the post-training workflow explicit: collect/rank first, then
    # generate an aggregate visual review, and export only after inspection.
    # The merged plotter tolerates incomplete training folders and includes
    # every completed scored run in its CSV/PNG outputs.
    collect_script = root / '_03_collect_results.sh'
    collect_script.write_text(f'''#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")" && pwd)"
exec "${{PYTHON_BIN:-python3}}" {quote(project / 'ANALYSIS/04-TRAINING/report_training_models.py')} \\
  --training-dir "$HERE/01-training" "$@"
''')
    merged_script = root / '_04_plot_merged_results.sh'
    merged_script.write_text(f'''#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")" && pwd)"
bash "$HERE/_03_collect_results.sh"
exec "${{PYTHON_BIN:-python3}}" {quote(project / 'ANALYSIS/04-TRAINING/plot_merged_results.py')} \\
  --training-dir "$HERE/01-training" \\
  --report-dir "$HERE/02-results" "$@"
''')
    old_export = root / '_04_export_best_model.sh'
    if old_export.exists():
        old_export.unlink()
    export_script = root / '_05_export_best_model.sh'
    export_script.write_text(f'''#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")" && pwd)"
PROJECT_DIR="$(cd -- "$HERE/../../.." && pwd)"
    exec "${{PYTHON_BIN:-python3}}" {quote(project / 'ANALYSIS/04-TRAINING/export_best_models.py')} \\
  --report-dir "$HERE/02-results" \\
  --destination "$PROJECT_DIR/05-EVALUATION/$(basename -- "$HERE")" "$@"
''')
    for path in (collect_script, merged_script, export_script):
        path.chmod(path.stat().st_mode | 0o110)
        subprocess.run(['bash', '-n', str(path)], check=True)
    print('Prepared training.sbatch, _00_validate.sh and _01_run_models.sh. No jobs submitted.')
    print(f'Validate: bash {root / "_00_validate.sh"}')
    print(f'Train:    bash {root / "_01_run_models.sh"}')



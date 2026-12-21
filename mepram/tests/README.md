# Tests

These are automated **software checks**, not patient test sets or production model
selection scripts. They check label encoding, train-only preprocessing, ranking by
validation instead of test scores, benchmark-to-training handoff, separate cascade
stage contracts, and saved-model prediction consistency. They help catch changes
that silently alter results. They are not required for each prediction or training
run, but should run when the relevant code changes.

From `DOC/bd-tools`, in the modelling environment:

```bash
python -m pytest mepram/tests
```

Post-training candidate preparation, collection, selection and export belong in
[production](../production/README.md).

Use this folder for pytest tests and small synthetic test data.

- Put pytest modules under `tests/`.
- Put tiny non-sensitive fixtures under `tests/data/`.
- Put local ad hoc outputs under `playground/` instead; that folder is ignored
  except for its `.gitignore`.

# Flaky Test Report - 2026-12-09

## Summary

- **Flaky tests**: 2
- **Newly flaky** (last 7 days): 2
- **Resolved**: 0
- **Total tests analyzed**: 33210
- **CI runs analyzed**: 60

---

## Flaky Tests

| Test | Failure Rate | Failures | Flaky Score | Last Failed |
|------|--------------|----------|-------------|-------------|
| `...st_fractions_change_during_prefetch_keeps_labels[sampler]` 🆕 | 20.0% (20/100) | 20 | 0.40 | 2026-12-06 |
| `...t_fractions_change_during_prefetch_keeps_labels[ensemble]` 🆕 | 19.0% (19/100) | 19 | 0.38 | 2026-12-07 |


### Newly Flaky Tests

- `test/rb/test_ensemble.py::TestEnsemble::test_fractions_change_during_prefetch_keeps_labels[sampler]`
- `test/rb/test_ensemble.py::TestEnsemble::test_fractions_change_during_prefetch_keeps_labels[ensemble]`

---

## Configuration

- Minimum failure rate: 5%
- Maximum failure rate: 95%
- Minimum failures required: 2
- Minimum executions required: 3

---

*Generated at 2026-12-09T06:23:17.326096+00:00*
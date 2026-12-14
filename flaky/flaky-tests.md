# Flaky Test Report - 2026-12-14

## Summary

- **Flaky tests**: 2
- **Newly flaky** (last 7 days): 2
- **Resolved**: 0
- **Total tests analyzed**: 33310
- **CI runs analyzed**: 60

---

## Flaky Tests

| Test | Failure Rate | Failures | Flaky Score | Last Failed |
|------|--------------|----------|-------------|-------------|
| `...st_fractions_change_during_prefetch_keeps_labels[sampler]` 🆕 | 14.9% (27/181) | 27 | 0.30 | 2026-12-14 |
| `...t_fractions_change_during_prefetch_keeps_labels[ensemble]` 🆕 | 13.8% (25/181) | 25 | 0.28 | 2026-12-14 |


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

*Generated at 2026-12-14T06:32:10.670719+00:00*
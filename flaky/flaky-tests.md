# Flaky Test Report - 2026-12-11

## Summary

- **Flaky tests**: 5
- **Newly flaky** (last 7 days): 2
- **Resolved**: 0
- **Total tests analyzed**: 33210
- **CI runs analyzed**: 60

---

## Flaky Tests

| Test | Failure Rate | Failures | Flaky Score | Last Failed |
|------|--------------|----------|-------------|-------------|
| `...ripts/test_examples.py::test_example[satellite-sac-async]` 🆕 | 30.4% (7/23) | 7 | 0.61 | 2026-12-11 |
| `...les/scripts/test_examples.py::test_example[satellite-sac]` 🆕 | 30.4% (7/23) | 7 | 0.61 | 2026-12-11 |
| `...t_fractions_change_during_prefetch_keeps_labels[ensemble]` | 21.2% (35/165) | 35 | 0.42 | 2026-12-10 |
| `...st_fractions_change_during_prefetch_keeps_labels[sampler]` | 15.2% (25/165) | 25 | 0.30 | 2026-12-11 |
| `...test_sampler_ensemble_config[strategy1-expected_members1]` | 5.3% (10/187) | 10 | 0.11 | 2026-12-10 |


### Newly Flaky Tests

- `.github/unittest/examples/scripts/test_examples.py::test_example[satellite-sac-async]`
- `.github/unittest/examples/scripts/test_examples.py::test_example[satellite-sac]`

---

## Configuration

- Minimum failure rate: 5%
- Maximum failure rate: 95%
- Minimum failures required: 2
- Minimum executions required: 3

---

*Generated at 2026-12-11T06:20:55.398587+00:00*
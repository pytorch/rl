# Flaky Test Report - 2026-12-13

## Summary

- **Flaky tests**: 4
- **Newly flaky** (last 7 days): 2
- **Resolved**: 0
- **Total tests analyzed**: 33214
- **CI runs analyzed**: 60

---

## Flaky Tests

| Test | Failure Rate | Failures | Flaky Score | Last Failed |
|------|--------------|----------|-------------|-------------|
| `...ripts/test_examples.py::test_example[satellite-sac-async]` 🆕 | 47.4% (9/19) | 9 | 0.95 | 2026-12-13 |
| `...les/scripts/test_examples.py::test_example[satellite-sac]` 🆕 | 47.4% (9/19) | 9 | 0.95 | 2026-12-13 |
| `...t_fractions_change_during_prefetch_keeps_labels[ensemble]` | 20.3% (37/182) | 37 | 0.41 | 2026-12-12 |
| `...st_fractions_change_during_prefetch_keeps_labels[sampler]` | 13.2% (24/182) | 24 | 0.26 | 2026-12-12 |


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

*Generated at 2026-12-13T06:21:09.940220+00:00*
# Flaky Test Report - 2026-12-19

## Summary

- **Flaky tests**: 13
- **Newly flaky** (last 7 days): 13
- **Resolved**: 0
- **Total tests analyzed**: 33273
- **CI runs analyzed**: 60

---

## Flaky Tests

| Test | Failure Rate | Failures | Flaky Score | Last Failed |
|------|--------------|----------|-------------|-------------|
| `...st_fractions_change_during_prefetch_keeps_labels[sampler]` 🆕 | 17.1% (33/193) | 33 | 0.34 | 2026-12-18 |
| `...t_fractions_change_during_prefetch_keeps_labels[ensemble]` 🆕 | 10.9% (21/193) | 21 | 0.22 | 2026-12-18 |
| `...ota_trainer_config_runs_in_output_dir[a2c_trainer/config]` 🆕 | 6.2% (12/193) | 12 | 0.12 | 2026-12-19 |
| `...ota_trainer_config_runs_in_output_dir[cql_trainer/config]` 🆕 | 6.2% (12/193) | 12 | 0.12 | 2026-12-19 |
| `...ta_trainer_config_runs_in_output_dir[ddpg_trainer/config]` 🆕 | 6.2% (12/193) | 12 | 0.12 | 2026-12-19 |
| `...ota_trainer_config_runs_in_output_dir[dqn_trainer/config]` 🆕 | 6.2% (12/193) | 12 | 0.12 | 2026-12-19 |
| `...ota_trainer_config_runs_in_output_dir[iql_trainer/config]` 🆕 | 6.2% (12/193) | 12 | 0.12 | 2026-12-19 |
| `...ota_trainer_config_runs_in_output_dir[ppo_trainer/config]` 🆕 | 6.2% (12/193) | 12 | 0.12 | 2026-12-19 |
| `...rainer_config_runs_in_output_dir[ppo_trainer/config_ewma]` 🆕 | 6.2% (12/193) | 12 | 0.12 | 2026-12-19 |
| `...ainer_config_runs_in_output_dir[reinforce_trainer/config]` 🆕 | 6.2% (12/193) | 12 | 0.12 | 2026-12-19 |
| `...ota_trainer_config_runs_in_output_dir[sac_trainer/config]` 🆕 | 6.2% (12/193) | 12 | 0.12 | 2026-12-19 |
| `...ota_trainer_config_runs_in_output_dir[td3_trainer/config]` 🆕 | 6.2% (12/193) | 12 | 0.12 | 2026-12-19 |
| `..._trainer_config_runs_in_output_dir[tdmpc2_trainer/config]` 🆕 | 6.2% (12/193) | 12 | 0.12 | 2026-12-19 |


### Newly Flaky Tests

- `test/rb/test_ensemble.py::TestEnsemble::test_fractions_change_during_prefetch_keeps_labels[sampler]`
- `test/rb/test_ensemble.py::TestEnsemble::test_fractions_change_during_prefetch_keeps_labels[ensemble]`
- `test/test_configs.py::test_sota_trainer_config_runs_in_output_dir[a2c_trainer/config]`
- `test/test_configs.py::test_sota_trainer_config_runs_in_output_dir[cql_trainer/config]`
- `test/test_configs.py::test_sota_trainer_config_runs_in_output_dir[ddpg_trainer/config]`
- `test/test_configs.py::test_sota_trainer_config_runs_in_output_dir[dqn_trainer/config]`
- `test/test_configs.py::test_sota_trainer_config_runs_in_output_dir[iql_trainer/config]`
- `test/test_configs.py::test_sota_trainer_config_runs_in_output_dir[ppo_trainer/config]`
- `test/test_configs.py::test_sota_trainer_config_runs_in_output_dir[ppo_trainer/config_ewma]`
- `test/test_configs.py::test_sota_trainer_config_runs_in_output_dir[reinforce_trainer/config]`
- `test/test_configs.py::test_sota_trainer_config_runs_in_output_dir[sac_trainer/config]`
- `test/test_configs.py::test_sota_trainer_config_runs_in_output_dir[td3_trainer/config]`
- `test/test_configs.py::test_sota_trainer_config_runs_in_output_dir[tdmpc2_trainer/config]`

---

## Configuration

- Minimum failure rate: 5%
- Maximum failure rate: 95%
- Minimum failures required: 2
- Minimum executions required: 3

---

*Generated at 2026-12-19T06:17:34.975617+00:00*
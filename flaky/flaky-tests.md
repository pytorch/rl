# Flaky Test Report - 2026-12-16

## Summary

- **Flaky tests**: 13
- **Newly flaky** (last 7 days): 13
- **Resolved**: 0
- **Total tests analyzed**: 33252
- **CI runs analyzed**: 60

---

## Flaky Tests

| Test | Failure Rate | Failures | Flaky Score | Last Failed |
|------|--------------|----------|-------------|-------------|
| `...st_fractions_change_during_prefetch_keeps_labels[sampler]` 🆕 | 18.0% (35/194) | 35 | 0.36 | 2026-12-15 |
| `...t_fractions_change_during_prefetch_keeps_labels[ensemble]` 🆕 | 9.3% (18/194) | 18 | 0.19 | 2026-12-14 |
| `...ota_trainer_config_runs_in_output_dir[a2c_trainer/config]` 🆕 | 5.1% (10/194) | 10 | 0.10 | 2026-12-15 |
| `...ota_trainer_config_runs_in_output_dir[cql_trainer/config]` 🆕 | 5.1% (10/194) | 10 | 0.10 | 2026-12-15 |
| `...ta_trainer_config_runs_in_output_dir[ddpg_trainer/config]` 🆕 | 5.1% (10/194) | 10 | 0.10 | 2026-12-15 |
| `...ota_trainer_config_runs_in_output_dir[dqn_trainer/config]` 🆕 | 5.1% (10/194) | 10 | 0.10 | 2026-12-15 |
| `...ota_trainer_config_runs_in_output_dir[iql_trainer/config]` 🆕 | 5.1% (10/194) | 10 | 0.10 | 2026-12-15 |
| `...ota_trainer_config_runs_in_output_dir[ppo_trainer/config]` 🆕 | 5.1% (10/194) | 10 | 0.10 | 2026-12-15 |
| `...rainer_config_runs_in_output_dir[ppo_trainer/config_ewma]` 🆕 | 5.1% (10/194) | 10 | 0.10 | 2026-12-15 |
| `...ainer_config_runs_in_output_dir[reinforce_trainer/config]` 🆕 | 5.1% (10/194) | 10 | 0.10 | 2026-12-15 |
| `...ota_trainer_config_runs_in_output_dir[sac_trainer/config]` 🆕 | 5.1% (10/194) | 10 | 0.10 | 2026-12-15 |
| `...ota_trainer_config_runs_in_output_dir[td3_trainer/config]` 🆕 | 5.1% (10/194) | 10 | 0.10 | 2026-12-15 |
| `..._trainer_config_runs_in_output_dir[tdmpc2_trainer/config]` 🆕 | 5.1% (10/194) | 10 | 0.10 | 2026-12-15 |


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

*Generated at 2026-12-16T06:16:54.339708+00:00*
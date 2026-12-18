# Flaky Test Report - 2026-12-18

## Summary

- **Flaky tests**: 13
- **Newly flaky** (last 7 days): 13
- **Resolved**: 0
- **Total tests analyzed**: 33223
- **CI runs analyzed**: 45

---

## Flaky Tests

| Test | Failure Rate | Failures | Flaky Score | Last Failed |
|------|--------------|----------|-------------|-------------|
| `...st_fractions_change_during_prefetch_keeps_labels[sampler]` 🆕 | 21.5% (42/195) | 42 | 0.43 | 2026-12-18 |
| `...t_fractions_change_during_prefetch_keeps_labels[ensemble]` 🆕 | 11.8% (23/195) | 23 | 0.24 | 2026-12-18 |
| `...ota_trainer_config_runs_in_output_dir[a2c_trainer/config]` 🆕 | 5.1% (10/195) | 10 | 0.10 | 2026-12-17 |
| `...ota_trainer_config_runs_in_output_dir[cql_trainer/config]` 🆕 | 5.1% (10/195) | 10 | 0.10 | 2026-12-17 |
| `...ta_trainer_config_runs_in_output_dir[ddpg_trainer/config]` 🆕 | 5.1% (10/195) | 10 | 0.10 | 2026-12-17 |
| `...ota_trainer_config_runs_in_output_dir[dqn_trainer/config]` 🆕 | 5.1% (10/195) | 10 | 0.10 | 2026-12-17 |
| `...ota_trainer_config_runs_in_output_dir[iql_trainer/config]` 🆕 | 5.1% (10/195) | 10 | 0.10 | 2026-12-17 |
| `...ota_trainer_config_runs_in_output_dir[ppo_trainer/config]` 🆕 | 5.1% (10/195) | 10 | 0.10 | 2026-12-17 |
| `...rainer_config_runs_in_output_dir[ppo_trainer/config_ewma]` 🆕 | 5.1% (10/195) | 10 | 0.10 | 2026-12-17 |
| `...ainer_config_runs_in_output_dir[reinforce_trainer/config]` 🆕 | 5.1% (10/195) | 10 | 0.10 | 2026-12-17 |
| `...ota_trainer_config_runs_in_output_dir[sac_trainer/config]` 🆕 | 5.1% (10/195) | 10 | 0.10 | 2026-12-17 |
| `...ota_trainer_config_runs_in_output_dir[td3_trainer/config]` 🆕 | 5.1% (10/195) | 10 | 0.10 | 2026-12-17 |
| `..._trainer_config_runs_in_output_dir[tdmpc2_trainer/config]` 🆕 | 5.1% (10/195) | 10 | 0.10 | 2026-12-17 |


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

*Generated at 2026-12-18T06:17:22.199898+00:00*
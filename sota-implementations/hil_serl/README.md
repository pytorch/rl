# HIL-SERL in simulation

SAC with demos, human corrections and a learned success reward, following
Luo et al., "Precise and Dexterous Robotic Manipulation via Human-in-the-Loop
Reinforcement Learning" ([arXiv:2410.21845](https://arxiv.org/abs/2410.21845)).
Robosuite Lift stands in for the robot, a scripted controller for the person
who corrects the policy, and the simulator's success flag for the person who
answers reward questions.

The TorchRL documentation page "HIL-SERL in a nutshell"
(`docs/source/reference/hil_serl.rst`) explains how the method maps onto
TorchRL components. This file covers running the recipe.

## Setup

```bash
pip install robosuite h5py "mujoco<3.3.6"
export MUJOCO_GL=disabled OMP_NUM_THREADS=1
```

Pixel classifiers (`env.camera=agentview`) render images and need
`MUJOCO_GL=egl`. On a Mac, pass `network.device=cpu`; training on MPS learns
much worse.

The robomimic Lift demos (`low_dim_v15.hdf5`) are checked against the
simulator before training. Without `demos.path`, demos are recorded with the
scripted controller.

## Run

```bash
python hil_serl.py demos.path=/path/to/lift/ph/low_dim_v15.hdf5
python train_reward_classifier.py classifier.out=classifier.pt
python hil_serl.py method=vice_raq demos.path=... reward.classifier_path=classifier.pt
```

`method=` picks the reward and how it is checked:

| Method | Reward | Questions asked |
| --- | --- | --- |
| `oracle` (default) | the simulator | none |
| `hil_serl` | fixed classifier | none |
| `claimed` | fixed classifier | recent claimed successes, at most 20 per 1000 frames |
| `vice_raq` | classifier refit every 10 batches on the answers | the most confident states, 5 per 1000 frames |
| `hil_serl_review` | fixed classifier | every claimed success, until 100 are false |

Useful options:

- `compile.compile=false` turns off the compiled update, which otherwise
  about halves the run time.
- `checkpoint.path=... checkpoint.resume=true` saves and restores the run,
  including pending questions and a refit classifier.
- `logger.oracle_diagnostics=false` and `replay.store_oracle=false` keep the
  simulator's success flag out of the diagnostics and out of the stored data.
- `logger.onnx_latency=true` also times the exported ONNX policy.
- `collector.async_collection=true` collects in a separate process. It cannot
  be combined with `reward_model.refit_every`.

## Fixing a classifier

A policy soon finds states the classifier wrongly calls successes.
`hil_serl_review` follows the HIL-SERL authors: review the successes claimed
during RL, add the false ones to the classifier's failures, train it again,
and start RL again, until a whole run finds none.

```bash
python hil_serl.py method=hil_serl_review ... reward.classifier_path=classifier.pt feedback.answers_out=fp_0
python train_reward_classifier.py classifier.out=classifier_1.pt "classifier.extra_negatives=[fp_0]"
python hil_serl.py method=hil_serl_review ... reward.classifier_path=classifier_1.pt feedback.answers_out=fp_1 protocol.round=1
```

A round stops after 100 false positives;
`protocol.stop_after_false_positives=0` runs it in full. Each run writes
`protocol.json`, whose totals go back in through `protocol.prior_*` so the
rounds add up. `sota-check/run_hil_serl_review.sh` runs the whole loop.

For a pixel classifier (a frozen ResNet-18 with a small head), add
`env.camera=agentview` to both scripts and `classifier.input=pixels` to the
classifier script. The policy keeps reading the state. The replay buffers
then store images, so lower `replay.online_capacity` and
`replay.demo_capacity` (40000 and 20000 fit in 50 GB).

## Expected results

Lift, 40k frames, final success over 30 evaluation episodes, mean of 10 seeds
with 95% bootstrap intervals. Human time counts 3 s per question plus the
takeovers.

| Method | Classifier | Success | Questions | Human time |
| --- | --- | --- | --- | --- |
| `oracle` | none | 76% (66-85) | | 2 min |
| `hil_serl` | state | 7% | | |
| `claimed` (5 seeds) | state | 49% | 360 | |
| `vice_raq` | state | 70% | 197 | |
| `vice_raq`, `demos.cut=classifier` | state | 67% (55-77) | 200 | 12 min |
| `vice_raq`, `demos.cut=classifier` | pixels | 54% (40-66) | 200 | 13 min |
| `hil_serl_review`, up to 6 rounds | state | 63% (58-69) | 1208 | 74 min |
| `hil_serl_review`, up to 6 rounds | pixels | 66% (53-79) | 1176 | 72 min |

- An unchecked classifier is fooled even at about 1% held-out error: the
  policy learns to close the gripper near the cube without lifting it.
- Pixel classifiers are fooled less often: 6 of 10 seeds hit 100 false
  positives in the first round, against all 10 state seeds.
- With `hil_serl_review`, 6 of 10 seeds reach a round with no false positive,
  after 2 to 5 retrainings.
- A clean round certifies the classifier, not the policy. Two clean state
  classifiers, each trained on with 6 seeds (100 evaluation episodes), gave
  52% (11-71) and 72% (50-93) with 2 false positives in 12 runs, so judge a
  classifier over several seeds.

## Scope

Validated on robosuite Lift only, with the scripted human and synchronous
collection. Compared with the paper, the policy reads the state rather than
camera images, the gripper is one continuous action rather than a separate
discrete critic, and the simulator answers the reward questions. SAC uses the
authors' settings with 10 critics; with the entropy term in the critic's
target (`optim.backup_entropy=true`) or fewer critics, training often
collapses on this task.

Every environment is seeded with `env.seed`, and robosuite draws its initial
states from the global NumPy generator, so training and evaluation share one
random stream.

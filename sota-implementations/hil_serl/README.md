# HIL-SERL in simulation

SAC with demos, human corrections and a learned success reward, following
Luo et al., "Precise and Dexterous Robotic Manipulation via Human-in-the-Loop
Reinforcement Learning" ([arXiv:2410.21845](https://arxiv.org/abs/2410.21845)).
Robosuite Lift stands in for the robot and a scripted controller for the
person.

## How it works

- Corrections: the scripted controller takes over when the policy stalls or
  leaves the workspace, for up to `intervention.max_takeover` steps, with
  some noise.
- Replay: one demo buffer and one online buffer. Each batch takes
  `replay.demo_fraction` of its samples (half by default) from the demo
  buffer, and corrected steps are stored in both.
- Reward: the simulator's success (`reward.source=oracle`) or a success
  classifier (`reward.source=classifier`). A success also ends the episode.
  The simulator's success is always logged for evaluation, and the loss never
  reads it in classifier mode.
- SAC: settings from the authors' code (discount 0.97, batch 256, critic
  updated twice per actor update, no entropy term in the critic's target),
  with 10 critics. With the entropy term (`optim.backup_entropy=true`) or with
  fewer critics, training often collapses on this task.

## Setup

```bash
pip install robosuite h5py "mujoco<3.3.6"
export MUJOCO_GL=disabled OMP_NUM_THREADS=1
```

Pixel classifiers (`env.camera=agentview`) render images, so they need
`MUJOCO_GL=egl` instead.

The robomimic Lift demos (low_dim_v15.hdf5) were recorded with robosuite 1.5
at 20 Hz. The script checks that the simulator reproduces them before
training. Without a demo file, demos are recorded with the scripted
controller instead.

On a Mac, pass `network.device=cpu`: training on the MPS device learns much
worse, for reasons not yet known.

## Run

```bash
python hil_serl.py demos.path=/path/to/lift/ph/low_dim_v15.hdf5
```

The script runs the recipe as an `OfflineToOnlineTrainer` whose hooks decide
how rewards are produced and checked; `method=` picks a configuration of them
(the simulator's reward by default). The update is compiled with CUDA graphs
by default, which about halves the run time; `compile.compile=false` turns it
off. The logs include the true evaluation success, how often the human takes
over and the total time the human spent correcting.

## Methods

```bash
python train_reward_classifier.py classifier.out=classifier.pt
python hil_serl.py method=hil_serl demos.path=... reward.classifier_path=classifier.pt
python hil_serl.py method=claimed demos.path=... reward.classifier_path=classifier.pt
python hil_serl.py method=vice_raq demos.path=... reward.classifier_path=classifier.pt
```

The classifier script labels Lift states with the simulator, keeps 200
successes and 1000 failures, and saves the held-out error rates next to the
model.

| Method | Questions | Answered by | Reward model |
| --- | --- | --- | --- |
| `oracle` | none | | the simulator |
| `hil_serl` | none | | fixed classifier |
| `claimed` | recent claimed successes, at most 20 per 1000 frames | the simulator, standing in for a person | fixed classifier |
| `vice_raq` | the most confident states, 5 per 1000 frames | the simulator | classifier refit every 10 batches on the answers, the demos and 1000 assumed failures |
| `hil_serl_review` | every claimed success, until 100 are false | the simulator | fixed classifier; answers are recorded, not written back |

## Fixing a classifier

The policy soon finds states the classifier wrongly calls successes.
`hil_serl_review` is how the HIL-SERL authors fix a classifier: a person
checks the successes it claims during RL, the false ones are saved
(`feedback.answers_out`) and added to its failures, and it is trained again,
until a whole run reviews claimed successes and finds no false ones:

```bash
python hil_serl.py method=hil_serl_review ... reward.classifier_path=classifier.pt feedback.answers_out=fp_0
python train_reward_classifier.py classifier.out=classifier_1.pt "classifier.extra_negatives=[fp_0]"
python hil_serl.py method=hil_serl_review ... reward.classifier_path=classifier_1.pt feedback.answers_out=fp_1 protocol.round=1
```

A round stops after `protocol.stop_after_false_positives` false positives
(100); pass `protocol.stop_after_false_positives=0` to run a round in full.
The demos are ended and labelled by the classifier (`demos.cut=classifier`),
as the authors do. Each run writes `protocol.json`; pass its totals back
through `protocol.prior_*` so the rounds of one seed add up their questions
and human time.

With `env.camera=agentview`, the environment also renders an 84x84 image,
and `train_reward_classifier.py classifier.input=pixels env.camera=agentview`
trains a classifier on it: a frozen ImageNet ResNet-18 with a small head,
trained with random shifts, like the paper's image classifiers. The policy
keeps reading the state. Demos are rendered from their saved simulator
states.

## What the trainer does

The trainer stores interventions in both buffers (`offline_copy_key`),
updates the actor every second critic update (`SACOptimizationStepper`), and
the hooks in `torchrl.trainers.reward_feedback` record where each reward came
from, write answers back to every stored copy and relabel the rest after a
refit. `checkpoint.path=... checkpoint.resume=true` saves and restores all of
it, including questions not asked yet and the refit classifier.

The simulator's success flag is read only by the answerer and by
diagnostics: `logger.oracle_diagnostics=false` turns the diagnostics off and
`replay.store_oracle=false` drops the flag from the stored data. The logs
report the human cost (`human/`), the claimed and false successes and the
share of wrong rewards in replay (`reward/`, `replay/`), how the demo cut
agrees with the simulator (`demos/`), the classifier's held-out errors
(`classifier/`), the review rounds (`protocol/`), and the trainer's timings
(`time/`). `logger.onnx_latency=true` also times the policy in torch and
ONNX at each evaluation (`latency/`).

## Expected results

Lift, 40k frames, final success over 30 evaluation episodes, mean of 10 seeds with 95% bootstrap intervals. Questions are
answered by the simulator; human time counts 3 s per question plus the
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

The state classifier is wrong on about 1% of held-out states, yet the policy
soon learns to close the gripper near the cube without lifting it, which the
classifier calls a success. Pixel classifiers are fooled less often: 6 of 10
seeds hit 100 false positives in the first round against all 10 state
seeds. With `hil_serl_review`, 6 of 10 seeds reach a round with no false
positive for either classifier, after 2 to 5 retrainings; the others keep 1
to 26 per round. A clean round certifies the classifier, not the policy: as
every round trains a new policy, final success in those rounds ranged from
33% to 100%. Two clean state classifiers, each trained on with 6 seeds (100
evaluation episodes), gave 52% (11-71) and 72% (50-93) with 2 false
positives in 12 runs, so judge a classifier over several seeds.

## Scope

This recipe has been validated on robosuite Lift only, with the scripted
human and synchronous collection. Compared with the paper, the policy reads
the state rather than camera images, the gripper is one continuous action
rather than a separate discrete critic, and the simulator plays the person
who reviews claimed successes. The classifier is an MLP on the state by
default, or a frozen ResNet-18 on a camera image with
`classifier.input=pixels`. With `env.camera`, the replay buffers store the
images, so lower `replay.online_capacity` and `replay.demo_capacity` (40000
and 20000 fit in 50 GB). `collector.async_collection=true` runs the collector
in its own process, as the paper's actor does, but its effect on learning
has not been measured, and it cannot be combined with refits
(`reward_model.refit_every`), since the collector keeps its own copy of the
classifier.

Demos are cut at the simulator's first success unless `demos.cut=classifier`
(the default of `hil_serl_review`), so with a classifier reward a demo whose
states the classifier never calls a success carries no reward. Every
environment is seeded with `env.seed`, and robosuite draws its initial
states from the global NumPy generator, so training and evaluation share one
random stream, and with scripted demos the first training episodes start
from the same initial states as the demos. Evaluation episodes run to
`env.max_steps` after a success, so `eval/predicted_success` also counts a
classifier that fires a few frames after the simulator.

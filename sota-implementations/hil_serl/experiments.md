# Reward review on robosuite Lift

How much does a policy exploit a learned success reward? Evaluate the actor without the scripted intervener and compare the simulator's success flag with the classifier's prediction. Each episode runs for up to 100 steps. Either signal counts if it fires at any point in the episode.

## Review protocols

Start from a trained classifier. `method=claimed` asks the simulator to check up to 20 claimed successes per 1,000 online frames and patches their rewards in replay. `method=vice_raq` asks about the most confident states, up to five per 1,000 frames, refits the classifier every ten batches, and relabels unchecked transitions.

VICE-RAQ also uses a simulator label for **every retained demo transition** at refit time by default. Set `reward_model.labelled_demos=false` to omit these labels. Each run's `protocol.json` reports the number of demo labels supplied to refitting and the number of online questions separately. The initial classifier has its own training set, by default up to 200 positives and 1,000 negatives.

For review *between* runs, `method=hil_serl_review` checks every online claim. The policy trains from scratch each round. The classifier is retrained with all false positives collected so far. A round ends after 100 false positives or 40,000 frames. The release-check script allows up to six rounds and runs the last round to its frame limit. A round with at least one reviewed claim and no observed false positives is reported alongside its question count. A classifier that rarely predicts success can meet that condition with very little evidence. [Multi-round runner](../../sota-check/run_hil_serl_review.sh)

The release launcher assigns seeds starting at zero. Each replicate uses its seed for classifier training and policy training across all review rounds.

When resuming a fixed-classifier run with `checkpoint.resume=true`, supply the original classifier file. The checkpoint records its SHA-256 digest, so a byte-identical copy can be used at another path. Older checkpoints have no digest and require the original file to reproduce their rewards.

For example, from the recipe directory:

```bash
python train_reward_classifier.py
python hil_serl.py method=vice_raq
python hil_serl.py method=hil_serl_review feedback.answers_out=fp_0
# If the review saved false positives, include them in the next fit.
python train_reward_classifier.py classifier.out=round_1.pt "classifier.extra_negatives=[fp_0]"
python hil_serl.py method=hil_serl_review reward.classifier_path=round_1.pt protocol.round=1
```

For a pixel reward, use `MUJOCO_GL=egl` on Linux, set `env.camera=agentview` for both scripts and pass `classifier.input=pixels` when training the classifier. The actor still observes state. Replay stores images, so choose capacities and a storage device that fit the run.

## Historical comparison

These runs predate the corrections to demo actions and simulator seeding. They used a four-component online action and dropped rotation commands from recorded demonstrations. The figures describe those runs. The current seven-component recipe needs a fresh learning benchmark.

Each run used robomimic Lift demonstrations and 40,000 online frames per full round. Success is the mean fraction of 30 evaluation episodes per seed in which the cube was lifted. There were ten seeds except for `claimed` (five). Parentheses give the reported 95% bootstrap intervals where available.

| Method | Reward input | Success | Online questions | Demo labels supplied to online refits | Estimated online human time |
| --- | --- | ---: | ---: | --- | ---: |
| Oracle | Simulator | 76% (66–85) | 0 | 0 | 2 min |
| Fixed classifier | State | 7% | 0 | 0 | — |
| Claimed successes | State | 49% | 360 | 0 | — |
| VICE-RAQ | State | 70% | 197 | 961 | — |
| VICE-RAQ, classifier cuts demos | State | 67% (55–77) | 200 | Every retained transition in 20 demos | 12 min |
| VICE-RAQ, classifier cuts demos | Pixels | 54% (40–66) | 200 | Every retained transition in 20 demos | 13 min |
| Between-run review | State | 63% (58–69) | 1,208 | 0 | 74 min |
| Between-run review | Pixels | 66% (53–79) | 1,176 | 0 | 72 min |

Time includes online takeovers at 20 Hz and three seconds per question. Recording demonstrations and labelling the initial classifier data are outside that estimate. The simulator cut kept 961 transitions through first success across the first 20 Lift PH demos. The classifier-cut demo count depends on where each seed's classifier first predicts success. Between-run review uses its answered online questions to train the next round's classifier.

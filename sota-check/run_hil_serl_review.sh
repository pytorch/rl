#!/bin/bash

#SBATCH --job-name=hil_serl_review
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=slurm_logs/hil_serl_review_%j.txt
#SBATCH --error=slurm_errors/hil_serl_review_%j.txt

seed=${1:-0}
current_commit=$(git rev-parse --short HEAD)
project_name="torchrl-example-check-$current_commit"
group_name="hil_serl_review"
repo_root=$(git rev-parse --show-toplevel) || exit 1
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl OMP_NUM_THREADS=1
recipe="$repo_root/sota-implementations/hil_serl"
out=hil_serl_review_${SLURM_JOB_ID}
mkdir -p $out
exit_status=0
negatives=""
questions=0
false_positives=0
seconds=0
for round in 0 1 2 3 4 5; do
  python "$recipe/train_reward_classifier.py" classifier.seed="$seed" \
    classifier.input=pixels \
    env.camera=agentview \
    "classifier.extra_negatives=[$negatives]" \
    classifier.out=$out/classifier_$round.pt \
    hydra.run.dir=$out/classifier_$round || { exit_status=$?; break; }
  python "$recipe/hil_serl.py" env.seed="$seed" \
    method=hil_serl_review \
    env.camera=agentview \
    replay.online_capacity=40000 \
    replay.demo_capacity=20000 \
    demos.path="${HIL_SERL_DEMOS:-null}" \
    reward.classifier_path=$out/classifier_$round.pt \
    feedback.answers_out=$out/negatives_$round \
    protocol.round=$round \
    protocol.stop_after_false_positives=$([ $round -eq 5 ] && echo 0 || echo 100) \
    protocol.prior_questions=$questions \
    protocol.prior_false_positives=$false_positives \
    protocol.prior_human_seconds=$seconds \
    logger.backend=wandb \
    logger.project="$project_name" \
    logger.group="$group_name" \
    hydra.run.dir=$out/round_$round || { exit_status=$?; break; }
  summary=$(python -c "import json; p = json.load(open('$out/round_$round/protocol.json')); print(int(p['reviewed_without_false_positives']), p['total_questions'], p['total_false_positives'], p['total_human_seconds'])") || { exit_status=$?; break; }
  read clean questions false_positives seconds <<< "$summary"
  [ "$clean" -eq 1 ] && break
  if [ ! -d $out/negatives_$round ]; then
    echo "round $round reviewed no false successes, so the next classifier would be the same"
    break
  fi
  negatives="${negatives:+$negatives,}$out/negatives_$round"
done
echo "round reviewed without false positives=${clean:-0} after round $round: $questions questions, $false_positives false positives"

# Capture the exit status of the Python commands
# Write the exit status to a file
if [ $exit_status -eq 0 ]; then
  echo "${group_name}_${SLURM_JOB_ID}=success" >> report.log
else
  echo "${group_name}_${SLURM_JOB_ID}=error" >> report.log
fi
exit "$exit_status"

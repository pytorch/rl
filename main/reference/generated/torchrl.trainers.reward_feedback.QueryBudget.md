# QueryBudget

*class*torchrl.trainers.reward_feedback.QueryBudget(*rate: float*)[[source]](../../_modules/torchrl/trainers/reward_feedback.html#QueryBudget)

Hands out questions at a fixed rate per 1000 collected frames.

Whole questions are handed out after each batch. Unused ones are lost, so
the budget cannot be saved up for later.

Parameters:

**rate** (*float*) - questions per 1000 frames.

accrue(*frames: int*) → int[[source]](../../_modules/torchrl/trainers/reward_feedback.html#QueryBudget.accrue)

Adds the credit earned by `frames` frames and returns the whole questions.
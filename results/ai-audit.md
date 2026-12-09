# AI coding tool audit

Codex adapted the course PointNet and data loader, implemented the paired stress tests, and assembled results from saved predictions. Unit tests, the fixed-batch check, and independent aggregation of prediction rows were used to verify the generated work.

## A real verification failure

The generated smoke protocol used 25 epochs on a single frozen batch of 32 shapes. Each such epoch contains just one optimizer update. The code also required 90% evaluation-mode accuracy on that batch. Loss fell from 2.4470 to 0.5767 but the best accuracy was 62.5%, so the check stopped the experiment. The standard training epochs contain 113 optimizer updates each.

The corrected smoke protocol gives the identical batch 100 updates. The first 25 loss and accuracy pairs matched the failed run exactly. At update 36 the model first reached 90.625%; at update 100 it reached 100%, with loss 0.0096 and finite gradients. The threshold, batch, seed, optimizer and production training budget were held fixed. The controlled rerun isolates the update budget as sufficient to explain the initial failure of this diagnostic.

Evidence: [25-update trace](smoke-25-updates.csv) and [100-update trace](smoke/train-input.csv). The column named validation_accuracy in these two smoke logs measures accuracy on the memorized training batch. In the full runs it measures held-out validation accuracy.

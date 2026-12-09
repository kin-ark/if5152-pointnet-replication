# How robust is PointNet to a changed point cloud?

IF5152 · Track 3D-1 · Reproducibility and failure analysis · December 2026

A compact PointNet classified 84.36% of the 908 ModelNet10 test shapes correctly. Shuffling the coordinates in the input list preserved every prediction. Keeping half the points cost 0.46 percentage points, while rotating the same shapes freely in three dimensions cost 64.54 points. Across this experiment, losing a familiar upright orientation mattered far more than losing half of the surface samples.

## The two published claims

Qi et al. classify an object by applying the same learned function to each XYZ point, taking the maximum response in each feature channel, and passing that vector to a classifier. A permutation reorders the responses and preserves every maximum. Removing a point can remove a maximum. Rotating a point changes its coordinates before the feature function sees it. These three operations therefore make different predictions about robustness. [1]

| Target | Published result on ModelNet40 | Measured result on ModelNet10 |
| --- | --- | --- |
| Figure 6, left, random sampling | Reported 3.8% accuracy drop at 50% missing | 0.46 pp drop without alignment; 0.24 pp with input alignment |
| Table 5, no transform vs. 3×3 input transform | 87.1% to 87.9% (+0.8 pp) | 84.36% to 81.94% (−2.42 pp) |

Table 1. “pp” denotes percentage points. Our changes subtract clean and perturbed accuracies within a dataset. The paper describes its half-removal change as a 3.8% drop. Its random-sampling trend is the reference for this scaled replication; model width, category set and training protocol differ.

## What counts as a replication here?

The point-removal curve tests whether classification degrades gradually as fewer surface points remain. The input alignment comparison asks whether enabling a learned 3×3 matrix improves clean classification. Either direction of change is informative. We also test upright and unrestricted rotations to isolate a failure that a clean accuracy score can conceal.

## Experimental setup

ModelNet10 contains ten categories. All 4,899 official meshes were accounted for, with zero rejected files. From 3,991 training objects, a stratified seeded split assigned 3,592 to training and 399 to validation. All 908 official test objects were reserved for final evaluation. The split manifest identifies every object by relative path. [3]

Each mesh contributed 1,024 area-weighted random surface samples. Each fixed cloud was centered by its sample mean, scaled to a maximum radius of one, and converted from Z-up to Y-up. An upright chair was inspected after conversion. Every condition for a given object started from this same cloud.

| Setting | Published classification protocol | This experiment |
| --- | --- | --- |
| Training and compute | ModelNet40, TensorFlow, GTX 1080, 3–6 hours to converge | ModelNet10, PyTorch 2.11.0+cu128, RTX 3050 Laptop GPU |
| Optimizer | Adam, batch 32, initial LR 0.001, halved every 20 epochs | Adam, batch 32, fixed LR 0.001, 25 epochs |
| Pooled width and head | 1,024 channels; hidden widths 512 and 256 | 128 channels; one hidden layer of width 64 |
| Alignment and input | Table 5 includes separate input and feature transformations | XYZ only; two variants, with and without the 3×3 input T-Net |

Table 2. Hardware and training details for the original network are from the paper appendix. The authors’ implementation is available for comparison. [1, 2]

## Fair comparison

Both variants used identical initial shared-layer weights, shape order, random upright rotations, and coordinate jitter (standard deviation 0.02). They used cross-entropy and 20% classifier dropout, with training seed 42. The T-Net began at identity. The earliest checkpoint with maximum validation accuracy was selected independently for each variant. Evaluation froze both networks.

| Variant | Parameters | Selected epoch | Validation accuracy | 25-epoch time | Peak allocated GPU memory |
| --- | --- | --- | --- | --- | --- |
| No alignment | 34,634 | 24 | 90.48% | 26.8 s | 181.9 MiB |
| Input T-Net | 54,483 | 21 | 90.48% | 43.2 s | 238.5 MiB |

Table 3. Times sum the recorded training/validation epoch durations. The local runtime used Python 3.14.7, CUDA 12.8 and cuDNN 9.19. The driver reported 4,096 MiB total GPU memory.

## Robustness measurements

| Test condition | No alignment, accuracy (%) | Input T-Net, accuracy (%) |
| --- | --- | --- |
| Clean, 1,024 points | 84.36 | 81.94 |
| Shuffled point order | 84.36 ± 0.00 | 81.94 ± 0.00 |
| Rotation around upright Y axis | 84.47 ± 0.55 | 81.76 ± 0.75 |
| Uniform rotation in 3D | 19.82 ± 1.12 | 16.89 ± 1.00 |
| Keep 512 points | 83.90 ± 0.31 | 81.70 ± 0.09 |
| Keep 256 points | 82.89 ± 0.28 | 80.73 ± 0.27 |
| Keep 128 points | 81.04 ± 0.70 | 76.61 ± 0.45 |

Table 4. Each perturbed cell is the mean ± sample standard deviation across five draws on the same 908 objects. Seeds 101–105 determine each object’s perturbations. The same draws were applied to both variants. These standard deviations measure perturbation variability with fixed checkpoints.

![Accuracy as points are removed](results/dropout.png)

Figure 1. Subsampling used nested random subsets without replacement. Error bars show one standard deviation. Clean accuracy is a single reference point.

## What the curve explains

With no alignment, retaining one eighth of each cloud reduced accuracy by 3.33 pp. With T-Net the reduction was 5.33 pp. Redundant surface samples can preserve strong responses in each pooled feature. The fall in accuracy is compatible with this mechanism; the experiment did not identify the critical points for each prediction. At 512 points the drop was smaller than the paper reports in both variants. Dataset, architecture and training differences limit attribution of that gap.

## Failure analysis and AI audit

Both models preserved their clean predictions on all 4,540 shuffles per model, with maximum absolute logit drift of zero. In contrast, rotating an upright object freely reduced accuracy by 64.54 pp without alignment and 65.04 pp with T-Net. The rotation preserved the pairwise geometry and all 1,024 points. Accuracy stayed near clean under random yaw, the rotation used in training.

| Tilt of the original upright axis | Object-draw pairs | No alignment | Input T-Net |
| --- | --- | --- | --- |
| Within 30° of upright | 318 | 64.78% | 50.31% |
| From 30° to 150° | 3,900 | 15.46% | 13.41% |
| Within 30° of upside down | 322 | 28.26% | 26.09% |

Table 5. Post-hoc grouping of the same 4,540 uniform rotations per model. The broad middle band performed worst. This paired stress test isolates sensitivity to orientation. Whether training on unrestricted rotations would repair it requires a separate training ablation.

![An upright bathtub and the same rotated points](results/example.png)

Figure 2. Input T-Net, test bathtub 0107, draw 101. The upright bathtub was classified correctly. After rotation the classifier predicted a desk.

The clean alignment result also reversed the published direction. Both models correctly classified 700 shapes. Only the plain network succeeded on 66 and only the aligned network on 44, a net difference of 22 of 908. Equal peak validation accuracy did not translate to equal test accuracy. A single training seed and a reduced architecture limit any general claim about the benefit of T-Net.

## AI coding tool audit

Codex adapted the classifier, implemented paired perturbations, and assembled the measurements. Its first fixed-batch smoke protocol allowed only 25 optimizer updates and required 90% accuracy. It stopped at 62.5% even though loss fell from 2.4470 to 0.5767. Repeating the identical batch with 100 updates reproduced the first 25 values, crossed 90% at update 36, and reached 100% at update 100. The pass threshold and both full training budgets stayed fixed. Both traces are included in the repository.

[1] Qi et al., PointNet, CVPR 2017. https://arxiv.org/pdf/1612.00593
[2] Authors’ implementation. https://github.com/charlesq34/pointnet
[3] Princeton ModelNet. https://modelnet.cs.princeton.edu/

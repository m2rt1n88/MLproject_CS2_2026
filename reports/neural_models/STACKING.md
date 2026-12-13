# Neural models and fusion: stacking

## Forward screen

| candidate | fold 2 | fold 3 | fold 4 | fold 5 | pooled acc | pooled log loss | pooled Brier | wins vs release | wins vs scaled | passes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| logistic_regression_enhanced | 0.6482 | 0.6546 | 0.6439 | 0.6690 | 61.38% | 0.65329 | 0.23075 | - | - | control |
| scaled_logistic_regression_enhanced | 0.6491 | 0.6545 | 0.6447 | 0.6699 | 61.38% | 0.65400 | 0.23103 | - | - | control |
| logistic_regression_enhanced+random_forest_31/mean | 0.6518 | 0.6564 | 0.6475 | 0.6687 | 61.32% | 0.65567 | 0.23187 | 1 | 1 | no |
| logistic_regression_enhanced+random_forest_31/convex | 0.6482 | 0.6546 | 0.6439 | 0.6690 | 61.38% | 0.65329 | 0.23075 | 0 | 3 | no |
| logistic_regression_enhanced+random_forest_31/logit | 0.6491 | 0.6545 | 0.6447 | 0.6701 | 61.32% | 0.65406 | 0.23106 | 1 | 0 | no |
| logistic_regression_enhanced+mlp/mean | 0.6489 | 0.6553 | 0.6441 | 0.6659 | 61.26% | 0.65300 | 0.23066 | 1 | 3 | no |
| logistic_regression_enhanced+mlp/convex | 0.6482 | 0.6546 | 0.6439 | 0.6690 | 61.38% | 0.65329 | 0.23075 | 0 | 3 | no |
| logistic_regression_enhanced+mlp/logit | 0.6491 | 0.6545 | 0.6447 | 0.6699 | 61.38% | 0.65400 | 0.23103 | 1 | 1 | no |
| **logistic_regression_enhanced+lstm/mean** | 0.6468 | 0.6520 | 0.6425 | 0.6675 | 61.50% | 0.65166 | 0.23002 | 4 | 4 | yes |
| logistic_regression_enhanced+lstm/convex | 0.6480 | 0.6540 | 0.6430 | 0.6683 | 61.50% | 0.65275 | 0.23051 | 4 | 4 | yes |
| logistic_regression_enhanced+lstm/logit | 0.6512 | 0.6543 | 0.6438 | 0.6685 | 61.46% | 0.65406 | 0.23107 | 3 | 3 | no |
| logistic_regression_enhanced+all/logit | 0.6512 | 0.6543 | 0.6439 | 0.6686 | 61.50% | 0.65411 | 0.23110 | 2 | 3 | no |

## Validation

| model | role | acc | log loss | Brier | delta log loss | 95% CI |
|---|---|---:|---:|---:|---:|---|
| logistic_regression_enhanced | control | 63.26% | 0.63378 | 0.22182 | +0.00000 | [+0.00000, +0.00000] |
| scaled_logistic_regression_enhanced | control | 63.26% | 0.63402 | 0.22191 | +0.00024 | [-0.00014, +0.00061] |
| logistic_regression_enhanced+random_forest_31/mean | diagnostic | 63.62% | 0.63528 | 0.22236 | +0.00150 | [-0.00214, +0.00513] |
| logistic_regression_enhanced+random_forest_31/convex | diagnostic | 63.36% | 0.63362 | 0.22174 | -0.00016 | [-0.00043, +0.00011] |
| logistic_regression_enhanced+random_forest_31/logit | diagnostic | 63.52% | 0.63401 | 0.22191 | +0.00023 | [-0.00015, +0.00061] |
| logistic_regression_enhanced+mlp/mean | diagnostic | 63.31% | 0.63459 | 0.22211 | +0.00081 | [-0.00054, +0.00213] |
| logistic_regression_enhanced+mlp/convex | diagnostic | 63.26% | 0.63382 | 0.22183 | +0.00004 | [-0.00010, +0.00018] |
| logistic_regression_enhanced+mlp/logit | diagnostic | 63.26% | 0.63402 | 0.22191 | +0.00024 | [-0.00014, +0.00061] |
| **logistic_regression_enhanced+lstm/mean** | **primary** | **63.36%** | **0.63238** | 0.22122 | -0.00140 | [-0.00364, +0.00084] |
| logistic_regression_enhanced+lstm/convex | diagnostic | 63.41% | 0.63279 | 0.22139 | -0.00099 | [-0.00206, +0.00006] |
| logistic_regression_enhanced+lstm/logit | diagnostic | 63.31% | 0.63363 | 0.22172 | -0.00015 | [-0.00152, +0.00119] |
| logistic_regression_enhanced+all/logit | diagnostic | 63.31% | 0.63363 | 0.22172 | -0.00015 | [-0.00152, +0.00119] |
| random_forest_31 | single model (diagnostic) | 61.59% | 0.64419 | 0.22641 | +0.01041 | [+0.00336, +0.01763] |
| mlp | single model (diagnostic) | 63.47% | 0.63616 | 0.22271 | +0.00238 | [-0.00020, +0.00492] |
| lstm | single model (diagnostic) | 63.67% | 0.63362 | 0.22183 | -0.00016 | [-0.00474, +0.00432] |

## Fitted weights

| recipe | models | weights |
|---|---|---|
| logistic_regression_enhanced | logistic_regression_enhanced | 1.000 |
| scaled_logistic_regression_enhanced | logistic_regression_enhanced | 0.972 |
| logistic_regression_enhanced+random_forest_31/mean | logistic_regression_enhanced+random_forest_31 | 0.500 / 0.500 |
| logistic_regression_enhanced+random_forest_31/convex | logistic_regression_enhanced+random_forest_31 | 0.965 / 0.035 |
| logistic_regression_enhanced+random_forest_31/logit | logistic_regression_enhanced+random_forest_31 | 0.972 / 0.001 |
| logistic_regression_enhanced+mlp/mean | logistic_regression_enhanced+mlp | 0.500 / 0.500 |
| logistic_regression_enhanced+mlp/convex | logistic_regression_enhanced+mlp | 0.950 / 0.050 |
| logistic_regression_enhanced+mlp/logit | logistic_regression_enhanced+mlp | 0.972 / 0.000 |
| logistic_regression_enhanced+lstm/mean | logistic_regression_enhanced+lstm | 0.500 / 0.500 |
| logistic_regression_enhanced+lstm/convex | logistic_regression_enhanced+lstm | 0.766 / 0.234 |
| logistic_regression_enhanced+lstm/logit | logistic_regression_enhanced+lstm | 0.734 / 0.202 |
| logistic_regression_enhanced+all/logit | logistic_regression_enhanced+random_forest_31+mlp+lstm | 0.734 / 0.000 / 0.000 / 0.202 |

## Forward weights of the primary recipe (logistic_regression_enhanced+lstm/mean)

| fold | rows fitted | weights |
|---:|---:|---|
| 2 | 910 | 0.500 / 0.500 |
| 3 | 2,404 | 0.500 / 0.500 |
| 4 | 3,587 | 0.500 / 0.500 |
| 5 | 4,702 | 0.500 / 0.500 |

## Reproduction

```powershell
python -B -m scripts.training.stack_models select --bases random_forest_31,mlp,lstm
python -B -m scripts.training.stack_models validate
python -B -m unittest tests.test_stack_models -v
```

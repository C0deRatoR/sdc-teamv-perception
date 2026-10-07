# P17 traffic-light classifier: results

Test set: 1197 crops from video clips never seen in training ({'lisa': 900, 'udacity': 297}). Train 3287, validation 450 crops.
CNN trained 40 epochs in 5 s on cuda; best validation accuracy 99.6%.

Spec P17: >= 97% held-out accuracy and beats or ties the SVM baseline -> accuracy MET (99.9%), baseline MET (SVM 85.6%).

### Hue rule (hand-tuned, used before training): 75.8%

Per-colour recall: red 80.9%, yellow 74.8%, green 70.5%
Per-source accuracy: lisa 76.6%, udacity 73.4%

| true \ predicted | red | yellow | green |
|---|---|---|---|
| red | 389 | 2 | 0 |
| yellow | 19 | 231 | 0 |
| green | 1 | 2 | 287 |

### Colour features + linear SVM (spec baseline): 85.6%

Per-colour recall: red 85.2%, yellow 86.7%, green 85.3%
Per-source accuracy: lisa 83.4%, udacity 92.3%

| true \ predicted | red | yellow | green |
|---|---|---|---|
| red | 410 | 48 | 23 |
| yellow | 30 | 268 | 11 |
| green | 32 | 28 | 347 |

### CNN (32 x 32 crops): 99.9%

Per-colour recall: red 100.0%, yellow 100.0%, green 99.8%
Per-source accuracy: lisa 99.9%, udacity 100.0%

| true \ predicted | red | yellow | green |
|---|---|---|---|
| red | 481 | 0 | 0 |
| yellow | 0 | 309 | 0 |
| green | 0 | 1 | 406 |

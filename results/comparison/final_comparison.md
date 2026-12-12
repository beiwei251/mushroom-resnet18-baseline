# All runs

Test set (4,365 images) and the clean subset without the 556 test images that have a near-duplicate in train (see results/leakage).
val_f1 is validation macro-F1; cover / ans_acc are the share of test images answered and the accuracy on them under the Unsure threshold chosen on validation.

| run | val_f1 | acc | top5 | macro_f1 | w_f1 | cover | ans_acc | clean_acc | clean_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen | 0.5767 | 0.5929 | 0.8625 | 0.5839 | 0.5927 | 0.3617 | 0.8879 | 0.5734 | 0.5649 |
| frozen_tta | 0.5962 | 0.6149 | 0.8747 | 0.6062 | 0.6146 | 0.4167 | 0.8824 | 0.5944 | 0.586 |
| finetune | 0.8058 | 0.7973 | 0.94 | 0.785 | 0.7956 | 0.817 | 0.8948 | 0.7755 | 0.7618 |
| finetune_tta | 0.8085 | 0.806 | 0.945 | 0.7945 | 0.8046 | 0.8273 | 0.8945 | 0.7855 | 0.7729 |
| finetune_320 | 0.8331 | 0.841 | 0.954 | 0.8307 | 0.8401 | 0.8795 | 0.9041 | 0.8238 | 0.8124 |
| finetune_320_tta | 0.8388 | 0.8442 | 0.9569 | 0.8345 | 0.8436 | 0.8914 | 0.9041 | 0.8275 | 0.8168 |
| ensemble_224_320 | 0.836 | 0.8428 | 0.9595 | 0.8328 | 0.8421 | 0.8942 | 0.8975 | 0.8249 | 0.8145 |
| ensemble_224_320_tta | 0.8414 | 0.8428 | 0.962 | 0.8327 | 0.8421 | 0.9008 | 0.8947 | 0.8252 | 0.8141 |

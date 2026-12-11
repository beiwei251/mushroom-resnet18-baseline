# frozen vs finetune

## Test metrics

| index | frozen | finetune |
| --- | --- | --- |
| accuracy | 0.5929 | 0.7973 |
| top5_accuracy | 0.8625 | 0.94 |
| macro_f1 | 0.5839 | 0.785 |
| weighted_f1 | 0.5927 | 0.7956 |
| unsure_threshold | 0.7888 | 0.223 |
| unsure_test_coverage | 0.3617 | 0.817 |
| unsure_test_answered_accuracy | 0.8879 | 0.8948 |

## Top 10 confused pairs of frozen, and counts for finetune

| true_species | predicted_as | frozen_count | share_of_true_class | same_genus | finetune_count |
| --- | --- | --- | --- | --- | --- |
| Pleurotus ostreatus | Pleurotus pulmonarius | 19 | 0.422 | True | 14 |
| Amanita flavoconia | Amanita augusta | 10 | 0.208 | True | 0 |
| Amanita phalloides | Amanita augusta | 9 | 0.188 | True | 3 |
| Cerioporus squamosus | Agaricus augustus | 8 | 0.092 | False | 1 |
| Trichaptum biforme | Trametes betulina | 7 | 0.175 | False | 3 |
| Fomitopsis mounceae | Ischnoderma resinosum | 7 | 0.175 | False | 1 |
| Trametes betulina | Stereum ostrea | 6 | 0.136 | False | 1 |
| Amanita calyptroderma | Amanita augusta | 6 | 0.122 | True | 1 |
| Panaeolus cinctulus | Panaeolina foenisecii | 5 | 0.238 | False | 4 |
| Flammulina velutipes | Mycena leaiana | 5 | 0.116 | False | 2 |

## Largest per-class F1 gains

| index | frozen_f1 | finetune_f1 | change |
| --- | --- | --- | --- |
| Laccaria ochropurpurea | 0.407 | 0.866 | 0.458 |
| Amanita brunnescens | 0.364 | 0.8 | 0.436 |
| Ganoderma curtisii | 0.395 | 0.8 | 0.405 |
| Tylopilus rubrobrunneus | 0.43 | 0.835 | 0.405 |
| Ischnoderma resinosum | 0.437 | 0.828 | 0.391 |
| Leucoagaricus americanus | 0.423 | 0.811 | 0.388 |
| Amanita phalloides | 0.405 | 0.783 | 0.378 |
| Psilocybe cyanescens | 0.441 | 0.814 | 0.373 |
| Psilocybe aztecorum | 0.25 | 0.615 | 0.365 |
| Agaricus xanthodermus | 0.333 | 0.667 | 0.333 |

## Largest per-class F1 drops

| index | frozen_f1 | finetune_f1 | change |
| --- | --- | --- | --- |
| Laricifomes officinalis | 0.652 | 0.667 | 0.014 |
| Amanita muscaria | 0.828 | 0.854 | 0.026 |
| Lycogala epidendrum | 0.853 | 0.88 | 0.027 |
| Artomyces pyxidatus | 0.942 | 0.971 | 0.029 |
| Grifola frondosa | 0.878 | 0.907 | 0.029 |

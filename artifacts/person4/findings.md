# Person 4: input monitoring findings

These are measured **input-only** results on the full training reference
(335,658 pairs), clean test (181,701 pairs) and changed test (the same 181,701
pairs). API predictions, NDCG@10 changes and request latency are covered
separately in the [verified replay results](../../docs/person3_results.md).
See `dataset_manifest.json` for corruption rules and hashes. The shared
`reports.zip` contains `reports/summary.json`, the CSV results and the three
Evidently HTML reports; duplicate loose CSV/JSON exports are excluded from Git.

| Measurement | Train | Clean test | Changed test |
| --- | ---: | ---: | ---: |
| Description missing | 49.85% | 50.03% | 74.99% |
| Mean query-term coverage | 0.5310 | 0.5343 | 0.4950 |
| Bullet-point fallback | 41.60% | 41.60% | 64.83% |

Description missingness rises by **24.97 percentage points** in the paired
test comparison. The requested 50% removal fraction applies to products with
an originally nonempty cleaned description, not to all rows. Bullet-point
fallback increases because that metadata is deliberately retained.

With the fixed 0.1 distance thresholds, **0/10** monitored features flag in
train-vs-clean, **4/10** in train-vs-changed, and **5/10** in clean-vs-changed.
No detected drift means no threshold crossing on these selected features;
it does not establish identical distributions or universal monitoring coverage.

The paired clean-vs-changed flags are:

| Feature | Distance | Method |
| --- | ---: | --- |
| Clean description length | 0.3569 | Normalized Wasserstein |
| Query-term coverage | 0.1263 | Normalized Wasserstein |
| Query/product Jaccard overlap | 0.1016 | Normalized Wasserstein |
| Description missingness | 0.1837 | Jensen–Shannon |
| Product-text source | 0.1855 | Jensen–Shannon |

Query length is unchanged in the paired comparison. Title length has a small
distance of 0.0082 despite 54,551 altered title rows: replacement with another
catalog title can preserve the marginal length distribution while changing
the query-product match. That is why length-only monitoring is insufficient.

Jaccard barely exceeds the threshold in the paired comparison (0.1016) and
does not exceed it against training (0.0932). Report both results rather than
treating threshold crossings as absolute proof of a qualitatively different
population. Several monitored features are correlated; drifted-feature counts
are summaries, not independent statistical evidence.

The experiment jointly changes titles and descriptions. It cannot separately
attribute a measured effect to either intervention without additional ablation
runs. Retained labels measure robustness to metadata corruption; this is not
evidence of concept drift. Ranking quality is measured separately with
Person 3's same-model clean/changed replays linked above.

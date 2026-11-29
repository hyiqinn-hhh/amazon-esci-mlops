# Person 1 findings and presentation notes

## Dataset and outcome
Amazon ESCI English Task 1; relevance labels E/S/C/I. Preserve the official test split.

                pairs  queries  products
project_split                           
test           181701     8956    164900
train          335658    16710    288609
validation      83995     4178     79665

## Data quality and implications
                      missing_or_blank_pairs  missing_or_blank_pct
query                                      0                  0.00
product_title                              0                  0.00
product_description                   209360                 49.89
product_bullet_point                   48605                 11.58
product_brand                          20446                  4.87
product_color                         129176                 30.78

Development queries with no positive gain: 0.
Normalized query overlap audit: [{'splits': 'train/validation', 'normalized_query_overlap': 0}, {'splits': 'train/test', 'normalized_query_overlap': 0}, {'splits': 'validation/test', 'normalized_query_overlap': 0}].
Product overlap is reported in split_overlap.csv; products can appear for different queries. This is a query-generalization benchmark, not a cold-product benchmark.
Use title and description text as features; preserve empty-field indicators for monitoring. Do not drop rows because descriptions are missing.
Long text requires tokenizer limits selected on training/validation data; character counts are not token counts.

## Evaluation
NDCG@10 with linear E=1/S=0.1/C=0.01/I=0 gains, macro query averaging, product-ID tie break, zero-IDCG=0.
Validation random-score sanity baseline only (not AutoML or a trained model): {'ndcg@10': 0.5762932276474577, 'queries': 4178, 'pairs': 83995, 'zero_idcg_queries': 0}.
No test performance has been measured.

## Suggested Person 1 slides
1. Dataset and target: English Task 1, official split counts, example query/candidates.
2. EDA: label_balance.png and candidate_groups.png; explain pair imbalance and query-level evaluation.
3. Input quality: missing_text.png and text_lengths.png; retain missing descriptions and inspect truncation.
4. Splits and metric: group validation by query, retain test, explain gains and NDCG@10.

## Handoff
Person 2: use train.parquet and validation.parquet for all tuning; log data_metadata.json and split-manifest hash in MLflow.
Person 3: score complete candidate groups; join returned scores to ground truth using query_id/product_id/product_locale and call evaluate_predictions.
Person 4: use monitoring_reference.parquet; change raw product_title and product_description in a separate test copy, regenerate corresponding *_text and length fields, preserve IDs and labels.
All members: report actual observations; input drift does not guarantee a quality drop or an alert.
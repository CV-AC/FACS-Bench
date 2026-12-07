# Released model outputs

`paper/` contains the raw outputs behind the paper, in the results layout of
`facs_bench/io.py`, gzip-compressed (`facs_bench.io.load_json` reads them directly).

| Path | Content | Models |
|---|---|---|
| `solo/<model>/<regime>.json.gz` | Solo responses + parsed predictions | all 17 |
| `reference/…`, `mismatched/…` | matched / mismatched Reference | all 17 |
| `solo_no_def/…`, `reference_no_def/…` | bare-AU-code ablation | 6 (Table 3) |
| `knowledge/description/<model>.json.gz` | Knowledge, 56 responses each | all 17 |
| `knowledge/muscle/…` | Knowledge with the muscle vocabulary | 15 open-source |
| `knowledge/with_def/…` | Knowledge "w/ Def." (Table 3): definition in the question, facial regions as options | 15 open-source |
| `grounding/<model>/<regime>.json.gz` | Grounding responses, options, predictions | all 17 |
| `grounding_no_def/…` | bare-AU-code ablation | 6 (Table 3) |
| `readout/probes/<model>/<regime>_predictions.json.gz` | hard predictions of the linear probes | 15 open-source |
| `readout/probes/<model>/<regime>_metrics.json.gz` | probe F1 per AU | 15 open-source |
| `readout/gap_table.json` | readout gap, rebuilt by `scripts/run_readout.py gap` | 15 open-source |
| `baselines/<regime>/<arch>/` | supervised references: test F1 and predictions | ResNet-50, Swin-B |
| `human_study/<model>.jsonl` | responses + latency on the 224-trial subset | 3 (Table 4) |

Every record of a detection file is
`{"sample_id", "au", "y_true", "y_pred", "response"}`; `sample_id` joins with
`data/benchmark/<regime>_test.json`. Model keys are those of `facs_bench/models.py`.

```bash
python scripts/make_tables.py --results-dir outputs/paper
```

Not included: model checkpoints and cached features.

# [AAAI 2027] Are VLMs Ready for Facial Action Coding? FACS-Bench for Diagnosing Action Unit Detection Failures

Welcome to use the code from our paper "Are VLMs Ready for Facial Action Coding? FACS-Bench for Diagnosing Action Unit Detection Failures".

![Overview of FACS-Bench](docs/assets/fig2.png)

| Model | Solo Subtle | Solo Salient | Knowledge | Grounding Subtle | Grounding Salient | Reference Subtle | Reference Salient | Readout Subtle | Readout Salient |
|---|---|---|---|---|---|---|---|---|---|
| Llama-4-Scout | 28.91 | 50.93 | 35.71 | 80.98 | 84.83 | 42.76 | 64.67 | +0.45 | +8.65 |
| MedGemma-4B | 30.54 | 36.35 | 19.64 | 48.91 | 52.23 | 38.97 | 40.41 | +13.08 | +39.93 |
| MedGemma-27B | 10.70 | 23.96 | 42.86 | 41.84 | 44.50 | 15.90 | 33.44 | +8.02 | +22.84 |
| InternVL3.5-8B | 19.80 | 33.11 | 25.00 | 68.72 | 70.88 | 10.77 | 16.87 | +8.29 | +41.56 |
| InternVL3.5-14B | 31.63 | 53.50 | 35.71 | 78.48 | 78.95 | 32.95 | 58.29 | +2.40 | +18.30 |
| InternVL3.5-38B | 28.44 | 42.29 | 51.79 | 86.54 | 88.87 | 27.90 | 45.35 | +5.09 | +25.63 |
| Gemma-3-4B | 38.84 | 44.83 | 23.21 | 52.36 | 56.47 | 40.40 | 48.98 | +10.41 | +34.85 |
| Gemma-3-12B | 19.72 | 40.56 | 30.36 | 72.01 | 74.92 | 19.78 | 40.66 | +8.87 | +31.49 |
| Gemma-4-E4B | 10.81 | 35.44 | 30.36 | 62.88 | 67.90 | 14.57 | 29.51 | +8.54 | +28.14 |
| Qwen2.5-VL-7B | 34.99 | 63.32 | 35.71 | 61.41 | 62.82 | 21.62 | 42.53 | +4.30 | +13.50 |
| Qwen2.5-VL-32B | 31.86 | 61.04 | 39.29 | 77.73 | 79.20 | 32.58 | 62.37 | +2.59 | +9.19 |
| Qwen2.5-VL-72B | 37.58 | 59.26 | 50.00 | 80.47 | 82.98 | 44.66 | 64.63 | −2.45 | +0.97 |
| Qwen3-VL-8B | 32.00 | 55.18 | 23.21 | 76.70 | 80.46 | 38.47 | 62.78 | +5.61 | +12.17 |
| Qwen3.5-35B-A3B | 38.73 | 65.64 | 58.93 | 83.17 | 85.76 | 37.98 | 60.17 | +4.40 | +14.95 |
| Qwen3.6-27B | 30.31 | 54.61 | 60.71 | 80.47 | 83.32 | 40.60 | 64.45 | +0.07 | +3.89 |
| Gemini-3.5-Flash | 45.50 | 76.70 | 100.00 | 96.50 | 97.40 | 47.50 | 77.50 | – | – |
| GPT-5.4-mini | 43.93 | 57.43 | 96.43 | 66.62 | 67.06 | 45.76 | 52.48 | – | – |

Solo and Reference: mean per-AU F1 (%). Knowledge and Grounding: accuracy (%). Readout: readout gap Δ (×100).

## How to start

### Environment

```bash
conda create -n FACS-Bench python=3.12 -y
conda activate FACS-Bench
pip install -r requirements.txt
pip install --no-deps -e .
```

### Dataset

FACS-Bench is built from three datasets. Please request them from their providers:

- [DISFA](http://mohammadmahoor.com/disfa/): A Spontaneous Facial Action Intensity Database
- [BP4D](https://www.cs.binghamton.edu/~lijun/Research/3DFE/3DFE_Analysis.html): BP4D-Spontaneous: A High-Resolution Spontaneous 3D Dynamic Facial Expression Database
- [BP4D+](https://www.cs.binghamton.edu/~lijun/Research/3DFE/3DFE_Analysis.html): Multimodal Spontaneous Emotion Corpus for Human Behavior Analysis

The image–AU pairs we sampled are listed in `data/benchmark/`:

- Subtle: `subtle_train.json`, `subtle_test.json`
- Salient: `salient_train.json`, `salient_test.json`

Crop the faces, pack them, and set the dataset root:

```bash
python scripts/data/preprocess_faces.py --input-dir /raw/disfa --output-dir /crops/disfa --numeric-names --index-offset -1 --only-benchmark disfa
python scripts/data/preprocess_faces.py --input-dir /raw/bp4d --output-dir /crops/bp4d --numeric-names --only-benchmark bp4d
python scripts/data/preprocess_faces.py --input-dir /raw/bp4dplus --output-dir /crops/bp4dplus --numeric-names --only-benchmark bp4dplus

export FACS_BENCH_DATASET_ROOT=/path/to/datasets
python scripts/data/build_lmdb.py --frames-dir /crops/disfa --dataset disfa --only-benchmark
python scripts/data/build_lmdb.py --frames-dir /crops/bp4d --dataset bp4d --only-benchmark
python scripts/data/build_lmdb.py --frames-dir /crops/bp4dplus --dataset bp4dplus --only-benchmark
```

### Project structure

```
FACS-Bench
├── data
│   ├── benchmark        # image-AU pairs, splits, neutral references, Grounding questions
│   └── human_study      # 224-trial subset shared by human annotators and VLMs
├── facs_bench
│   ├── tasks            # Solo / Reference, Knowledge, Grounding
│   ├── readout          # linear probes and the readout gap
│   ├── baselines        # ResNet-50 and Swin-B references
│   ├── api              # closed-source model outputs
│   ├── human            # human study
│   ├── data             # benchmark construction and loading
│   └── models.py        # the evaluated open-source VLMs
├── scripts              # entry points
├── outputs/paper        # raw outputs of all 17 evaluated VLMs
└── tests
```

### Run

#### For open-source VLMs

Evaluate one model on all four dimensions:

```bash
python scripts/run_diagnosis.py --model qwen2.5-vl-7b
```

Evaluate one model on one dimension:

```bash
python scripts/run_diagnosis.py --model qwen2.5-vl-7b --dimensions knowledge
python scripts/run_diagnosis.py --model qwen2.5-vl-7b --dimensions grounding
python scripts/run_diagnosis.py --model qwen2.5-vl-7b --dimensions reference
python scripts/run_diagnosis.py --model qwen2.5-vl-7b --dimensions readout
```

`--model` takes any key in `facs_bench/models.py`.

#### For closed-source VLMs

Evaluate one model on Knowledge, Grounding, Solo, and Reference:

```bash
# Gemini
export GEMINI_API_KEY=...
python scripts/api/build_requests.py --providers gemini --out-dir results/api_gemini
python scripts/api/run_gemini_batch.py run --api-dir results/api_gemini
python scripts/api/score.py --provider gemini --model gemini-3.5-flash --api-dir results/api_gemini

# GPT
export OPENAI_API_KEY=...
python scripts/api/build_requests.py --providers openai --openai-model gpt-5.4-mini --chunk-size 300 --out-dir results/api_openai
python scripts/api/run_openai_batch.py run --api-dir results/api_openai
python scripts/api/score.py --provider openai --model gpt-5.4-mini --api-dir results/api_openai
```

Evaluate one model on one dimension by adding `--rounds` to `build_requests.py`:

```bash
python scripts/api/build_requests.py --providers gemini --rounds knowledge --out-dir results/api_gemini
python scripts/api/build_requests.py --providers gemini --rounds grounding --out-dir results/api_gemini
python scripts/api/build_requests.py --providers gemini --rounds detection --out-dir results/api_gemini   # Solo and Reference
```

Readout requires the frozen visual features and is available only for open-source VLMs.

#### For a new model

Add one line to `MODEL_REGISTRY` in `facs_bench/models.py` (key, display name, Hugging Face repository, revision, family):

```python
"my-vlm": ModelSpec("My-VLM", "org/My-VLM", "main", "my-family"),
```

Then run it like any other model:

```bash
python scripts/run_diagnosis.py --model my-vlm
```

This works for Hugging Face VLMs that load with `AutoModelForImageTextToText` and provide a chat template.

#### Slurm

`scripts/slurm/example.slurm` is a reference job script that runs one model on one GPU:

```bash
sbatch --export=ALL,MODEL=qwen2.5-vl-7b scripts/slurm/example.slurm
```

## License

The code is released under the [MIT License](LICENSE). DISFA, BP4D, and BP4D+ are governed by their own licenses; this repository does not redistribute any images.

## Citation

```bibtex
@inproceedings{jiang2027facsbench,
  title     = {Are VLMs Ready for Facial Action Coding? FACS-Bench for Diagnosing Action Unit Detection Failures},
  author    = {Jiang, Yan and Yu, Hao and Wei, Mengting and Sun, Licai and Wei, Hui and Chen, Haoyu and Zhao, Guoying},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

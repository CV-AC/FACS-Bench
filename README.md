# [AAAI 2027] Are VLMs Ready for Facial Action Coding? FACS-Bench for Diagnosing Action Unit Detection Failures

Welcome to use the code from our paper "Are VLMs Ready for Facial Action Coding? FACS-Bench for Diagnosing Action Unit Detection Failures".

<p align="center">
Yan Jiang<sup>1,2</sup>, Hao Yu<sup>1,2</sup>, Mengting Wei<sup>1,2</sup>, Licai Sun<sup>1,2</sup>, Hui Wei<sup>1,2</sup>, Haoyu Chen<sup>2</sup>, Guoying Zhao<sup>1,2,✉</sup>
</p>

<p align="center">
<sup>1</sup>ELLIS Institute Finland<br>
<sup>2</sup>Center for Machine Vision and Signal Analysis (CMVS), University of Oulu<br>
<sup>✉</sup>Corresponding author<br>
{yan.jiang, guoying.zhao}@oulu.fi
</p>

[Project Page](https://cv-ac.github.io/FACS-Bench)

![Overview of FACS-Bench](docs/assets/fig2.png)

**Overview of FACS-Bench.** (a) Benchmark construction: target images are sampled from DISFA, BP4D, and BP4D+, each paired with a neutral reference of the same subject, and AU activations are divided into *Subtle* (intensity 1–2) and *Salient* (intensity 3–5). (b) Four-dimensional diagnosis: *Knowledge* (does the VLM know what the AU means?), *Grounding* (does it know where the AU appears?), *Reference* (can it use the neutral face for comparison?), and *Readout* (is the AU information in its visual features reflected in its answer?).

![Capability-level results on FACS-Bench](docs/assets/table1.png)

**Capability-level results on FACS-Bench.** *Solo* and *Reference* report mean per-AU F1 (%), with the change relative to *Solo* in parentheses. *Knowledge* and *Grounding* report accuracy (%). *Readout* reports the readout gap Δ (×100). The best closed-source and open-source results are in bold and underlined, respectively.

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
  author    = {Yan Jiang and Hao Yu and Mengting Wei and Licai Sun and Hui Wei and Haoyu Chen and Guoying Zhao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

# LogiVul

**LogiVul: Logic Guided Structured Reasoning with Decoupled Knowledge for LLM-based Vulnerability Detection**

LogiVul is a function-level vulnerability detection method based on large language models. Its Constraint Satisfaction and Functional Equivalence (CSFE) framework organizes detection into security requirement generation, defensive provision verification, and coverage adjudication. Historical knowledge is separated into vulnerability-side knowledge for identifying security requirements and patch-side knowledge for verifying defensive provisions.

The reasoning process consists of six components:

| Component | Name |
| --- | --- |
| C1 | Intrinsic Requirement Auditor |
| C2 | Historical Requirement Matcher |
| C3 | Requirement Consolidation Engine |
| C4 | Generic Supply Evaluator |
| C5 | Historical Supply Verifier |
| C6 | Logic based Adjudication Resolver |

Evaluation uses PairVul, which contains 586 vulnerable–patched function pairs across ten CWE categories. The vulnerable and patched versions are analyzed independently.

## Installation

Create a Python 3.12 environment and install the dependencies:

```bash
conda create -n logivul python=3.12 -y
conda activate logivul

python -m pip install openai spacy rank-bm25 tqdm json-repair
python -m spacy download en_core_web_sm
```

Run the following commands from the repository root. Shell examples use Bash.

## Data and knowledge

Place test files in [data/test](./data/test/) and the prepared knowledge files in [output/aug_knowledge](./output/aug_knowledge/).


## Model configuration

Configure the provider endpoint and provider-specific options in [utils/llm_client.py](./utils/llm_client.py). Use an API model identifier supported by that endpoint.

For DeepSeek, set:

```bash
export DEEPSEEK_API_KEY="your-api-key"
```

or set in `os.environ["DEEPSEEK_API_KEY"] = "sk-xxx"` run_logivul.py.

Qwen uses the `DASHSCOPE_API_KEY` environment variable. The example below uses `deepseek-flash`, the identifier used by the experiment launcher. 

## Run detection

Choose an experiment name and create its output directory:

```bash
export TRAIL_NAME="logivul_ds"
mkdir -p "output/$TRAIL_NAME"
```

Run [src/logivul.py](./src/logivul.py):

```bash
python src/logivul.py \
  --input_file_name Linux_kernel_CWE-119_testset.json \
  --knowledge_file_name linux_kernel_CWE-119_knowledge.json \
  --output_file_name linux_kernel_CWE-119_result_deepseek-flash.json \
  --model_name deepseek-flash \
  --summary_model_name deepseek-flash \
  --retrieval_top_k 10 \
  --max_knowledge 3 \
  --thread_pool_size 40 \
  --retry_times 5 \
  --model_settings "temperature=0.01"
```

or simple run:

```bash
python run_logivul.py
```

## Evaluate results

Keep the same `TRAIL_NAME` and run [evaluate/evaluate_result.py](./evaluate/evaluate_result.py):

```bash
python evaluate/evaluate_result.py \
  --input_files linux_kernel_CWE-119_result_deepseek-flash.json
```

or simple run:
```bash
python run_evaluate_result.py
```

## Outputs

For the example above:

```text
output/logivul_ds/
├── linux_kernel_CWE-119_result_deepseek-flash.json
├── token_counter/
│   └── CWE-119_token_counter.json
└── metrics/
    ├── linux_kernel_CWE-119_result_deepseek-flash_metrics.json
    └── total_metrics.json
```



# ReqRefineLoop

ReqRefineLoop refines requirements through scope expansion and independent checking. Given a root goal and its domain description, it builds a goal tree one level at a time by generating, checking, selecting and revising candidate refinements.

## Project Structure

| Path | Contents |
| --- | --- |
| [`src/`](src/) | ReqRefineLoop implementation |
| [`configs/`](configs/) | Model settings, prompts and runtime parameters |
| [`data/instances.json`](data/instances.json) | 20 requirements and their sources |

## Installation

Use x86-64 Linux (Ubuntu 24.04), Python 3.12, Git and NVIDIA GPUs with BF16 support. Make sure the GPU driver is compatible with your PyTorch build.

Run these commands from the project root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Model Configuration

| Model | Role |
| --- | --- |
| Gemma 4 31B IT or GLM-4.7-Flash | Generate and revise candidate refinements |
| Qwen3.8-27B | Extract obligations from the parent goal and verify textual evidence |
| MiniCheck-Flan-T5-Large | Score how well the subgoals support the parent goal |
| DeBERTa-v3-large | Assess contradiction and entailment |

See [`configs/models.json`](configs/models.json) for model versions and [`configs/full.json`](configs/full.json) for runtime parameters.

The example uses Gemma 4 31B IT. Sign in with a Hugging Face account that has access to the models, then download the models and the NLTK sentence tokenizer.

```bash
hf auth login
python src/run.py prepare --generator gemma
```

Start the generation and checking servers in separate terminals with the virtual environment active. This example uses four 48 GB GPUs for the two servers and a fifth GPU for MiniCheck and DeBERTa.

```bash
CUDA_VISIBLE_DEVICES=0,1 python src/run.py serve gemma
```

```bash
CUDA_VISIBLE_DEVICES=2,3 python src/run.py serve qwen
```

To use GLM-4.7-Flash, specify `--generator glm` for both `prepare` and `refine`, and start the generation server with `serve glm`.

## Quick Start

The adaptive cruise control example (`C9`) has the following root goal.

> The desired speed of the driver shall be maintained.

Once both servers are ready, activate the virtual environment in a third terminal and run the following command.

```bash
CUDA_VISIBLE_DEVICES=4 python src/run.py refine --case C9 --seed 202 --output output/cruise
```

ReqRefineLoop reads the root goal and domain description from `data/instances.json` and creates `output/cruise` to store the results. The output directory must not already exist.

## Input and Output

### Input

To run another bundled requirement, replace `C9` with its ID.

For your own requirement, replace `--case C9` with `--input path/to/requirement.json`. Supply a single JSON object with the following fields.

| Field | Description |
| --- | --- |
| `root_goal` | Root goal in English |
| `domain_description` | Domain description |

The requirements are adapted from published studies and the [PURE dataset](https://doi.org/10.5281/zenodo.7118517). Each entry in `data/instances.json` cites its source. Ferrari, Spagnolo and Gnesi released PURE under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Output

| File | Contents |
| --- | --- |
| `tree.json` | Goal tree, refinement relations and reasons for stopping expansion |
| `decisions.json` | Candidate refinements, independent checks, selections and revisions |

In the check records, C, S, N and M denote consistency, sufficiency, non-triviality and minimality, respectively.

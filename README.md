<p align="center">
  <img src="assets/eurekabench-logo.png" alt="EurekaBench" width="113">
</p>

# EurekaBench: Measuring Agentic Ability to Discover New Scientific Insights

[![Website](https://img.shields.io/badge/Website-eurekabench.github.io-105864?style=for-the-badge)](https://eurekabench.github.io)
[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2610.00492-b31b1b?style=for-the-badge)](https://arxiv.org/abs/2610.00492)

EurekaBench is an expert-verified benchmark of 26 open scientific problems across six scientific domains ( *Neuroscience, Geophysics, Plasma Physics, Astrophysics, Computer Science and Chemistry* ), to evaluate whether AI agents can discover new scientific insights through the experiment loop.

Our evaluation framework tests three axes of scientific discovery: agents' ability to follow known scientific constraints, the predictive accuracy of the discovered mechanisms, and whether these mechanisms yield scientific insights or inform future research.

EurekaBench runs on [Harbor](https://harborframework.com). Tasks are under `domains/<domain>/<problem>`; chemistry instances are under `domains/chemistry/reaction-discovery/multi-step-*`.

## Updates

- [2026/11/27] Updated tasks and added subscription mode.
- [2026/10/02] Initial release. More are coming soon.

## Requirements

- For the example below, a Linux machine with an NVIDIA H100 GPU and the NVIDIA Container Toolkit (`nvidia-container-cli`)
- [Apptainer](https://apptainer.org)
- [uv](https://docs.astral.sh/uv/)
- For API mode, provide an API key for each provider used by the agent or judges. For subscription mode, install the Codex or Claude Code CLI on the host and sign in with the same user account that runs EurekaBench.
- For gated Hugging Face models, set `HF_TOKEN` to a token with access to the required models before building or running.
- For DREAMS astrophysics data, request access through the [official data-access page](https://dreams-project.readthedocs.io/en/latest/data_access.html), then run `eurekabench --domain astrophysics --problem baryonic-feedback --authorize-data` in an interactive terminal using the same account and home directory as your benchmark runs. The command stores the Globus token and verifies archive access.

## Example: running neural-dynamics

`neural-dynamics` asks the agent to explain how the nervous system of *C. elegans* organizes its neural activity into a hierarchy of locomotion commands.

### 1. Check the machine

The simulator of this problem also needs Java.

```bash
nvidia-smi --query-gpu=name --format=csv,noheader
nvidia-container-cli --version
apptainer --version
java -version
uv --version
```

### 2. Install EurekaBench

```bash
uv tool install git+https://github.com/EurekaBench/EurekaBench.git
```

### 3. Build the environment

```bash
eurekabench build neuroscience
```

This builds the sandbox image and the simulators of the neuroscience problems under `/tmp/$USER/eurekabench`.

### 4. Run the problem

Here Codex is both the agent and the judge:

```bash
export OPENAI_API_KEY="<YOUR-KEY>"
eurekabench run neuroscience neural-dynamics \
    --agent codex \
    --model gpt-5.6-sol \
    --judges codex:gpt-5.6-sol \
    --auth_mode=api \
    --gpu 0
```

This example uses a Codex API key. For a Codex subscription, run `codex login` on the host as the same user, omit the `export` line, and change to `--auth_mode=subscription`. To use Claude Code, select `claude-code` and a supported Claude model for the agent and judges. Claude API mode requires `ANTHROPIC_API_KEY`; Claude subscription mode requires `claude auth login` on the host and `--auth_mode=subscription`. The selected mode applies to the agent and every judge, so supply credentials for each provider in that mode.

The mechanism discovery stage lasts up to four hours in the sandbox with web search on, while the source papers and simulator sites are blocked. After submission, judges check scientific constraints (SC), the evaluator measures predictive accuracy (PA), and judges assess scientific insights (SI). PA and SI run even when SC is not perfect; the gated overall score is then zero.

### 5. Read the results

A completed run prints, for each judge and averaged over the judges, the scores for scientific constraints, predictive accuracy and insights, and the gated overall score.

The `run` command prints the trial directory. With the default output setting, it is `jobs/<timestamp>__<random-id>/neural-dynamics__<id>/` relative to the directory where you ran the command. The paths below are relative to that trial directory:

| Path                                | Content                                       |
| ----------------------------------- | --------------------------------------------- |
| `artifacts/workspace/mechanisms/` | what the agent handed in                      |
| `agent/`                          | the agent's trajectory                        |
| `verifier/reward.json`            | the four scores                               |
| `verifier/score.json`             | every verdict of every judge, with its reason |
| `verifier/eval_results.json`      | the evaluation on the test data               |
| `verifier/judges/`                | the judges' prompts, transcripts and notes    |
| `verifier/pipeline.json`          | verifier stage status and events              |

If verification fails after starting, inspect `verifier/pipeline.json` and `verifier/evaluation_error.json`; `verifier/reward.json` is written only for a completed evaluation.

## Question and Issue

Please contact Jiayi Geng at ogeng@cs.cmu.edu for any questions or issues.

## Citation

```bibtex
@misc{geng2026eurekabench,
  title         = {{EurekaBench}: Measuring Agentic Ability to Discover New Scientific Insights},
  author        = {Jiayi Geng and Zhengxuan Wu and Kevin S. Chen and Seungone Kim and Joseph Janssen and Zora Zhiruo Wang and Bhupalee Kalita and Runtian Gao and Aaron Ho and Andrew Oakleigh Nelson and Olexandr Isayev and Francisco Villaescusa-Navarro and Ching-Yao Lai and Howard Chen and Graham Neubig},
  year          = {2026},
  eprint        = {2610.00492},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2610.00492}
}
```

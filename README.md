# Neuralese: Textual vs. Latent Reasoning

An exploratory experiment comparing intermediate textual token feedback with direct hidden-state feedback in the same small GRU language model.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)

[Notebook](neuralese-textual-vs-latent-reasoning.ipynb) · [Kaggle](https://www.kaggle.com/code/lucalullo/neuralese-textual-vs-latent-reasoning) · [DEV article](https://dev.to/lucalullo/neuralese-textual-vs-latent-reasoning-in-a-small-language-model-758)

[![Two five-step paths through one GRU: textual token feedback and direct hidden-state feedback. Saved results on 200 synthetic questions: 82% versus 86% accuracy and 7.050 versus 3.498 ms median inference latency.](project-infographic.png)](project-infographic.png)

## Overview

Can a small language model perform a fixed sequence of recurrent updates without selecting intermediate text tokens? This experiment compares two implementations using the same trained weights, number of recurrent steps and final single-token answer.

- **Textual:** project the hidden state onto the vocabulary, select an intermediate token and feed its embedding into the GRU cell.
- **Latent (Neuralese):** feed the hidden state directly into the GRU cell without selecting an intermediate token.

Both paths retain the recurrent state across five steps. The textual tokens are intermediate model outputs, not necessarily faithful explanations of its decisions.

The notebook contains a 21,995,237-parameter TensorFlow/Keras model with a 12,005-token vocabulary, a 768-dimensional embedding, one 768-unit GRU and a shared vocabulary projection.

## Methodology

The model is trained from scratch in three stages:

| Stage | Data | Epochs | Learning rate |
| --- | --- | ---: | ---: |
| Language modeling | WikiText-103 training split (98,395,736 tokens after tokenization) | 4 | 0.001 |
| Instruction tuning | Databricks Dolly 15K (15,011 examples) | 8 | 0.00025 |
| Reasoning exercises | 11,800 synthetic training examples | 40 | 0.0005 |

The saved execution completes all three stages. Training uses Adam with global gradient clipping, batches of 64 and a fixed seed of 42.

During joint reasoning training, both modes update the shared model through the mean of their final-answer losses. The textual mode also receives teacher-forced intermediate tokens and an additional intermediate-token loss weighted by 0.5. At evaluation time it selects its own intermediate tokens by argmax. The latent mode receives no intermediate-token supervision.

The notebook generates 3,000 groups of four synthetic tasks, with 50 groups used for evaluation (200 questions) and 2,950 for training (11,800 questions). It checks that exact training and evaluation prompts do not overlap. The two sets share generation templates, and reading and missing-information questions within a group share a story.

## Observed results

The following values come from the saved outputs of the included notebook, not a new or independently reproduced run.

| Category (50 questions each) | Textual | Latent |
| --- | ---: | ---: |
| Mathematics | 26/50 (52%) | 36/50 (72%) |
| Logic | 50/50 (100%) | 50/50 (100%) |
| Reading comprehension | 38/50 (76%) | 36/50 (72%) |
| Missing information | 50/50 (100%) | 50/50 (100%) |
| **Overall (200 questions)** | **164/200 (82%)** | **172/200 (86%)** |

The latent path is correct on 14 questions that the textual path misses; the textual path is correct on 6 questions that the latent path misses. The overall difference is four percentage points.

Both paths correctly answer all 50 missing-information questions with the expected token, `unknown`, and make no unsupported color guesses on those questions. On the 50 answerable reading questions, the textual path never predicts `unknown`, while the latent path does so once.

| Inference measurement | Textual | Latent |
| --- | ---: | ---: |
| Recurrent steps | 5 | 5 |
| Intermediate text tokens | 5 | 0 |
| Mean latency | 7.384 ms | 3.567 ms |
| Median latency | 7.050 ms | 3.498 ms |

The latent path has approximately 50.4% lower median latency in this recorded configuration. The benchmark warms up both compiled TensorFlow inference functions, measures 200 questions per mode in alternating order and synchronizes each prediction with `.numpy()`. Timing includes the encoded question's recurrent processing, five intermediate steps and final argmax; it excludes text tokenization, training, model loading and answer-string decoding.

The improvement in mathematics, decline in reading comprehension and unchanged logic and missing-information results illustrate task-specific differences. They do not establish generally superior reasoning or reduced hallucination.

## Getting started

Install the main Python dependencies in a compatible environment:

```bash
python -m pip install jupyter tensorflow numpy pandas pyarrow matplotlib
```

Open the [included notebook](neuralese-textual-vs-latent-reasoning.ipynb) to inspect the implementation and saved outputs, or run the [Kaggle notebook](https://www.kaggle.com/code/lucalullo/neuralese-textual-vs-latent-reasoning) with a TensorFlow-compatible GPU and the required inputs:

- [WikiText-103 Raw v1](https://huggingface.co/datasets/Salesforce/wikitext), two training Parquet shards.
- [Databricks Dolly 15K](https://huggingface.co/datasets/databricks/databricks-dolly-15k), JSONL file.
- Synthetic reasoning exercises generated by the notebook itself.

The notebook uses Kaggle's `/kaggle/input` and `/kaggle/working` paths and checks for a GPU. A local run requires adapting these paths, supplying the datasets and configuring GPU support. Dependency versions are not pinned. The saved execution metadata records approximately five hours of runtime; actual runtime depends on the environment.

The datasets, trained checkpoint and generated CSV files are not included. Running the notebook produces the model, vocabulary, answer and accuracy CSV files, and a comparison plot.

## Repository structure

```text
neuralese-textual-vs-latent-reasoning/
├── README.md
├── neuralese-textual-vs-latent-reasoning.ipynb
├── project-infographic.png
├── .gitignore
├── LICENSE
└── LICENSE-APACHE-2.0
```

## Limitations

- One small GRU architecture, one recorded execution and a narrow synthetic benchmark do not establish generalization to contemporary LLMs or real-world tasks.
- The evaluation uses related templates and tasks. As noted in the original project documentation, the evaluation set was reused during earlier configurations and is not an independent validation set.
- Both paths share the same trained weights, but their intermediate training supervision differs. The experiment does not isolate the effect of intermediate representations independently of the training objective.
- The accuracy difference is descriptive; no statistical significance analysis, repeated-seed evaluation or independent benchmark is supplied.
- Perfect performance on 50 missing-information exercises does not establish general hallucination resistance.
- Latency is hardware- and implementation-dependent. Energy use, memory use and overall computational cost were not measured.

The experiment compares two specific feedback mechanisms. Its results describe this implementation and benchmark rather than a general advantage of latent reasoning.

## Related projects

- [Building LLM](https://github.com/lucalullo/building-llm)
- [Building LLM Technologies](https://github.com/lucalullo/building-llm-technologies)
- [Building Neural Networks](https://github.com/lucalullo/building-neural-networks)

## License

The repository documentation and infographic are licensed under the [MIT License](LICENSE). The notebook retains the [Apache License 2.0](LICENSE-APACHE-2.0) identified for the original Kaggle implementation in the existing project documentation. Third-party datasets and dependencies are subject to their own terms.

## Author

Created by [Luca Lullo](https://github.com/lucalullo).

[Portfolio](https://www.lucalullo.dev/) · [Kaggle](https://www.kaggle.com/lucalullo) · [GitHub](https://github.com/lucalullo)

# Neuralese | One Model, Two Ways of Reasoning

**An experimental comparison of textual and latent reasoning using the same language model, trained from scratch with TensorFlow and Keras.**

Can latent reasoning match textual reasoning without generating intermediate text tokens? This project explores whether a language model can reason directly through its internal representations, comparing accuracy, resistance to unsupported answers and inference latency.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/lucalullo/neuralese-textual-vs-latent-reasoning)

[Kaggle notebook](https://www.kaggle.com/code/lucalullo/neuralese-textual-vs-latent-reasoning) · [GitHub repository](https://github.com/lucalullo/neuralese)

## At a glance

| | |
|---|---|
| **Research focus** | Textual vs. latent reasoning |
| **Architecture** | Recurrent language model (GRU) |
| **Trainable parameters** | 21,995,237 |
| **Vocabulary** | 12,005 tokens |
| **Training datasets** | WikiText-103, Databricks Dolly 15K, synthetic reasoning exercises |
| **Reasoning steps** | 5 per mode |
| **Benchmark** | 200 synthetic questions across four categories |
| **Textual accuracy** | 82% |
| **Latent accuracy** | 86% |
| **Median inference latency** | 7.050 ms vs. 3.498 ms |
| **Core libraries** | TensorFlow, Keras, NumPy, pandas |

## Project overview

This project investigates whether intermediate reasoning requires human-readable language.

A small language model is trained from scratch and learns two reasoning modes:

- **Textual reasoning:** generates five intermediate text tokens, feeding each selected token back into the network.
- **Latent reasoning (Neuralese):** reuses its internal hidden state directly for five steps, without generating intermediate text tokens.

Both modes use the same trained model and weights, followed by a final textual answer.

The objective is to explore the potential and limitations of continuous latent reasoning through a simple, reproducible and educational experiment.

## Architecture

```text
                   Input question
                         |
                   Shared GRU model
                         |
            +------------+------------+
            |                         |
     Textual reasoning         Latent reasoning
            |                         |
      Token selection           Hidden state
            |                         |
      Token embedding           Direct feedback
            |                         |
         5 steps                   5 steps
            |                         |
            +------------+------------+
                         |
                  Final text answer
```

Both reasoning modes perform five recurrent steps. The difference is how information is passed between those steps.

## Training

The model is trained in three stages:

| Stage | Dataset | Epochs | Objective |
|---|---|---:|---|
| Language modeling | WikiText-103 | 4 | Next-token prediction |
| Instruction tuning | Databricks Dolly 15K | 8 | Instruction following |
| Reasoning training | 11,800 synthetic exercises | 40 | Learning both reasoning modes |

The latent reasoning mode is explicitly trained through final-answer supervision and backpropagation, rather than imposed on an existing model at inference time.

The recorded training run took approximately 5 hours on a Kaggle Tesla T4 GPU.

## Benchmark and results

Both reasoning modes are evaluated on the same 200 questions.

| Category | Questions | Textual | Neuralese |
|---|---:|---:|---:|
| Mathematics | 50 | 52% | 72% |
| Logic | 50 | 100% | 100% |
| Reading comprehension | 50 | 76% | 72% |
| Missing information | 50 | 100% | 100% |
| **Overall accuracy** | **200** | **82%** | **86%** |

![Textual vs. latent reasoning accuracy across reasoning tasks](reasoning-results.png)

### Computational efficiency

| Measurement | Textual | Neuralese |
|---|---:|---:|
| Intermediate reasoning steps | 5 | 5 |
| Intermediate text tokens | 5 | 0 |
| Mean inference latency | 7.384 ms | 3.567 ms |
| Median inference latency | 7.050 ms | 3.498 ms |

In the recorded run, latent reasoning achieved:

- 4 percentage points higher overall accuracy;
- approximately 50% lower median inference latency;
- no intermediate text token generation.

Both modes correctly identified all 50 questions with missing information, producing no unsupported answers in that category.

These preliminary results suggest that latent reasoning can achieve comparable accuracy without generating intermediate text tokens. They do not establish general reasoning superiority or a reduction in hallucinations.

## Repository structure

```text
neuralese/
├── README.md
├── neuralese-textual-vs-latent-reasoning.ipynb
├── reasoning-results.png
├── .gitignore
└── LICENSE
```

## Getting started

The reference execution environment is **Kaggle**.

1. Open the [Kaggle notebook](https://www.kaggle.com/code/lucalullo/neuralese-textual-vs-latent-reasoning).
2. Add the WikiText-103 and Databricks Dolly 15K datasets.
3. Enable GPU acceleration.
4. Run all notebook cells.

For local execution, install the principal dependencies:

```bash
python -m pip install tensorflow numpy pandas jupyter
```

Download the datasets and update the input paths in the notebook.

## Datasets

- [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext)
- [Databricks Dolly 15K](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
- Synthetic reasoning exercises generated within the notebook.

## Limitations

- The experiment uses a small GRU architecture rather than a modern transformer-based LLM.
- Benchmark questions are synthetic and follow templates shared with the training exercises.
- The evaluation set was reused across different training configurations.
- The reported results come from a single run at the final training configuration.
- Resistance to unsupported answers is evaluated only within a narrow synthetic task.
- Inference latency depends on the hardware and implementation.
- Computational cost, energy consumption and generalization to real-world tasks are not established.

Further experiments are needed to assess reliability, generalization and computational efficiency.

## Related work

This project complements my work on language models, AI agents, neural networks and machine learning from scratch.

**[GitHub profile](https://github.com/lucalullo) · [Kaggle profile](https://www.kaggle.com/lucalullo)**

## License

The project code is distributed under the [MIT License](LICENSE). External datasets remain subject to their respective licenses.

## Author

Created by [Luca Lullo](https://github.com/lucalullo).

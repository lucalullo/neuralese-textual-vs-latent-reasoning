# Neuralese: Textual vs. Latent Reasoning

An exploratory experiment comparing intermediate textual reasoning and direct hidden-state feedback using the same small GRU language model, measuring accuracy, unsupported answers and inference latency.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg) [![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/lucalullo/neuralese-textual-vs-latent-reasoning)

[Kaggle notebook](https://www.kaggle.com/code/lucalullo/neuralese-textual-vs-latent-reasoning) · [GitHub repository](https://github.com/lucalullo/neuralese-textual-vs-latent-reasoning)

[![Two reasoning paths through one GRU: textual token feedback and latent hidden-state feedback. The reported benchmark shows 82% versus 86% accuracy and 7.050 versus 3.498 ms median latency.](project-infographic.png)](project-infographic.png)

[View full-size infographic](project-infographic.png)

## Overview

The original experiment reports a 21,995,237-parameter recurrent model with 12,005 vocabulary tokens. The model learns two modes: the textual path selects and re-embeds an intermediate token; the latent path passes the hidden state directly. Both paths use the same trained weights, five recurrent steps and a final textual answer. The local repository contains documentation, not the original notebook.

## Methodology

- Train the language model on WikiText-103 for 4 epochs, then instruction-tune on Databricks Dolly 15K for 8 epochs, as documented in the original experiment.
- Train both reasoning modes on 11,800 synthetic exercises for 40 epochs; the latent path learns through final-answer supervision and backpropagation.
- Evaluate both paths on the same 200 synthetic questions, 50 per category.
- Record accuracy and inference latency, and inspect responses to questions with missing information.

```text
Input question → shared GRU weights
    ├─ Textual: select token → embed → recurrent step (×5)
    └─ Latent: hidden state → direct recurrent feedback (×5)
Both paths → final textual answer
```

## Observed results

The original project documentation reports one final training configuration and the benchmark results below. They are reported observations; no local notebook export is available for independent reproduction.

| Category (50 questions each) | Textual | Latent |
| --- | ---: | ---: |
| Mathematics | 52% | 72% |
| Logic | 100% | 100% |
| Reading comprehension | 76% | 72% |
| Missing information | 100% | 100% |
| **Overall (200 questions)** | **82%** | **86%** |

| Runtime measurement | Textual | Latent |
| --- | ---: | ---: |
| Intermediate recurrent steps | 5 | 5 |
| Intermediate text tokens | 5 | 0 |
| Mean inference latency | 7.384 ms | 3.567 ms |
| Median inference latency | 7.050 ms | 3.498 ms |

The reported difference is +4 percentage points overall and approximately 50.4% lower median latency in the latent path. Mathematics improves while reading comprehension declines; logic and missing-information accuracy are unchanged. The two paths answer all 50 missing-information questions correctly in this narrow benchmark. These results do not establish generally superior reasoning or reduced hallucination in other tasks.

## Getting started

### Requirements

TensorFlow, Keras, NumPy, pandas and Jupyter. Consult the hosted notebook for the original execution environment and additional requirements.

For local study, install the main dependencies in a suitable Python environment:

```bash
python -m pip install jupyter tensorflow numpy pandas
```

### Data and execution

Open the hosted [Kaggle notebook](https://www.kaggle.com/code/lucalullo/neuralese-textual-vs-latent-reasoning), attach its specified datasets and follow the notebook's setup instructions. The experiment uses [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext), [Databricks Dolly 15K](https://huggingface.co/datasets/databricks/databricks-dolly-15k) and notebook-generated synthetic exercises. The reported run took about five hours on a Kaggle Tesla T4 GPU; runtime depends on the environment.

There is no local notebook, model checkpoint or dataset included in this repository. Use the hosted notebook as the execution reference.

## Repository structure

```text
neuralese-textual-vs-latent-reasoning/
├── README.md
├── project-infographic.png
├── .gitignore
└── LICENSE
```

## Documentation

- [Project infographic](project-infographic.png) - visual overview, results and interpretation.
- [Hosted Kaggle notebook](https://www.kaggle.com/code/lucalullo/neuralese-textual-vs-latent-reasoning) - reference implementation. Results in the README and infographic are based on the original project documentation and benchmark, not an independent rerun.

## Limitations

- One small GRU model, one reported final run and a narrow synthetic benchmark do not establish generalization to modern LLMs.
- Evaluation questions share templates with the synthetic training exercises, and the evaluation set was reused during earlier configurations.
- The observed accuracy difference is descriptive; no paired significance analysis or independent held-out benchmark is supplied.
- Perfect missing-information performance in 50 synthetic questions does not establish general hallucination resistance.
- Latency is implementation- and hardware-dependent; energy use and total computational cost were not measured here.
- This repository contains documentation only; the reported results have not been independently reproduced.

## Project status

Documentation-only repository. The original executable implementation remains on Kaggle. The results presented here describe the reported experiment, not a new run.

## Related projects

- [Building LLM](https://github.com/lucalullo/building-llm)
- [Building LLM Technologies](https://github.com/lucalullo/building-llm-technologies)
- [Building Neural Networks](https://github.com/lucalullo/building-neural-networks)

## License

The GitHub repository documentation is licensed under the [MIT License](LICENSE). The [hosted Kaggle notebook](https://www.kaggle.com/code/lucalullo/neuralese-textual-vs-latent-reasoning) lists a separate Apache License 2.0. Third-party datasets and dependencies are subject to their respective terms.

## Author

Created by [Luca Lullo](https://github.com/lucalullo).

[Portfolio](https://www.lucalullo.dev/) · [Kaggle](https://www.kaggle.com/lucalullo) · [GitHub](https://github.com/lucalullo)

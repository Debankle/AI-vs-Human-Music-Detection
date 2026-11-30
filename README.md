# AIHumanMusic

## An experiment in detecting whether an audio clip is AI generated or not

This project began because I was curious enough to listen to some AI-generated music with a spectrogram active, and noticed it peaked more often than I would expect.
From this I derived a hypothesis: because of the generative process, AI music would differ from conventionally recorded and mixed human music, either
having more random values at unusual frequencies (the generator has to pick whether or not to play a sound), or being smoother, lacking the variability and inconsistencies of human performance.

This project is complete. While there is further work I'd like to do, I am limited in both storage space (for more data and model weights) and computational power (I can't afford a GPU and must use my 12GB VRAM gaming one). I have covered what I initially intended to explore, and may conduct further research on the topic in the future.

## Key findings

- **Simple classifiers do well on the librosa features.** Classical (sklearn) models separate the two labels with very high accuracy. The `fma_sonics` test, which trains on every dataset except FreeMusicArchive and SONICS and tests on those two, consistently reached over 99%.
- **The models can also tell the datasets apart.** Dataset probes (see [below](#dataset-probe)) scored roughly 60% at identifying which dataset a sample came from, well above what chance would give for six datasets. So at least part of what the models learn may be dataset-specific rather than "AI vs human".
- **Simple CNNs were the most accurate neural models, but generalised worst.** They performed much worse when a whole dataset was held out than when only samples were held out, which fits the dataset-identification result above.
- **More complex architectures didn't help.** The LSTM was consistently the worst performer despite the data being a time progression, AST was second worst, and the VAE struggled most with overfitting.
- **I haven't established whether the models detect AI generation or just dataset artefacts.** See [Limitations](#limitations).

## Methodology

The initial idea was to take a spectrogram of audio files, representing how frequencies vary over the course of a song. Using datasets of both AI-generated and human-made music, these were divided into random slices of consistent size and used to train convolutional neural networks to classify them.

This was extended by using librosa's other functions (librosa is the library used to create the spectrograms) to extract as many other properties from the songs as possible. The effect of song length on these features is unknown, as AI-generated music was typically shorter than human-made music.

Several models were trained:

- **Classical models**, built with sklearn, trained purely on the librosa features, using a custom-built grid search to try as many combinations as possible.
- **Complex models**, built with PyTorch, trained on spectrograms across combinations of datasets: simple CNNs, an LSTM, AST, and a VAE.

Everything was written to be as general as possible so more datasets and models can be added later, which resulted in somewhat overcomplex and overengineered code.

## Datasets

All datasets were obtained from Hugging Face. Each has its own custom download and load function to handle its format and size.

| Dataset          | Label          | Link                                                                                   |
| ---------------- | -------------- | -------------------------------------------------------------------------------------- |
| FreeMusicArchive | Human          | [huggingface](https://huggingface.co/datasets/benjamin-paine/free-music-archive-large) |
| SONICS           | AI             | [huggingface](https://huggingface.co/datasets/awsaf49/sonics)                          |
| JamendoMaxCaps   | Human (subset) | [huggingface](https://huggingface.co/datasets/amaai-lab/JamendoMaxCaps)                |
| HAIM             | AI (subset)    | [huggingface](https://huggingface.co/datasets/mippia/HAIM)                             |
| AIME             | Hybrid         | [huggingface](https://huggingface.co/datasets/disco-eth/AIME)                          |
| ai_music_large   | Hybrid         | [huggingface](https://huggingface.co/datasets/SleepyJesse/ai_music_large)              |

**This repository contains only the code used to obtain and manage the data, not the data itself.** Each dataset remains under its own license, and you are responsible for checking and following those terms.

## Results

Initial analysis of the data was promising, particularly when graphing the librosa feature distributions by label.

![hist_top_ALL.png](outputs/analysis/v1/features/hist_top_ALL.png)

### Feature analysis with classical models

The feature distributions differ noticeably between labels, and the classical models picked up on this, some reaching very high accuracy. In the `fma_sonics` test (train on all datasets except FreeMusicArchive and SONICS, test on those two) accuracy was consistently above 99%, with other models doing nearly as well. For more detail, read the [report](outputs/analysis/v1/training/report.md).

Gaussian NonBinary model scored the four highest results out of every experiment, on different combinations of features in the `fma_sonics` test.

### Spectrogram analysis with complex models

A similar result was found with the complex models. Despite the data being a time progression, the LSTM was consistently the worst performer, and AST, while better, was still second worst.

The VAE performed below expectations. This could be due to the limited processing power available to train a larger model, as it struggled most with overfitting.

The simple CNNs were the most accurate. However, they performed much worse when trained with held-out datasets rather than just held-out samples. Combined with the dataset probe, this suggests that although they were accurate in training, the models were learning the datasets themselves to a significant extent.

The CNN and CNN with features added late, both scored 98% accuracy when trained and tested on a random split of all the data.

More detail can be seen in the [report](outputs/analysis/v1/training_nn/report.md).

### Dataset probe

To check whether the models were relying on dataset-specific features, I ran a "dataset probe": the same kind of model, but trained to predict **which dataset** a sample came from instead of whether it is AI or human. If a probe scores well above chance, the data contains features that identify the source dataset, and a model could use these as a shortcut instead of learning anything about AI generation.

I ran one probe for the classical models (on the librosa features) and one for the complex models (on the spectrograms), each a small model. Both scored roughly 60%, which is much higher than expected for six datasets with weighted classes.

What I can say is that datasets are identifiable. What I can't say is whether the AI/human classifiers actually used this as a shortcut, as I haven't explored it far enough. Identifying datasets might also be useful in its own right, for example in classifying which AI model generated a piece of music.

## Limitations

The major limitations were storage space and computational power. These are limitations of cost and might be resolved in the future.

More notably, data availability was limited:

- **Human-made music was scarce.** While there are datasets with a large amount, I didn't have the storage for them, and most human-made music is under licenses that prevent it being obtained. I have done my best to avoid violating any licenses during this research.
- **AI-generated music is far easier to obtain**, though it may also be unlicensed because of the material used to develop the generators (this is unclear). This left the datasets unbalanced, which I resolved as best I could.

Open questions and possible confounders:

- **Dataset shortcuts.** As described in the [dataset probe](#dataset-probe), the models may be identifying datasets rather than AI generation. In the held-out tests, each label is also represented by a single dataset, so a high score there could reflect differences between those two sources instead of a general AI/human signal.
- **Song length.** AI-generated music was typically shorter than human-made, and the effect on the extracted features is unknown.
- **Recording and encoding differences.** I haven't ruled out other differences between sources, such as sample rate, codec or compression, or loudness normalisation, any of which could separate datasets without having anything to do with how the music was made.

## Usage

The project uses [uv](https://docs.astral.sh/uv/) to manage dependencies and run everything. `uv run` will set up the environment on first use.

### Configuration

Copy `.env.example` to `.env` and fill in whatever you need. All variables are optional:

```bash
DATA_ROOT=

HF_DATASETS_CACHE=
HF_HUB_CACHE=

HF_TOKEN=
```

| Variable            | Purpose                                                              | Default                            |
| ------------------- | -------------------------------------------------------------------- | ---------------------------------- |
| `DATA_ROOT`         | Where downloaded datasets, extracted features and outputs are stored | The directory the code is run from |
| `HF_DATASETS_CACHE` | Hugging Face datasets cache location                                 | The standard Hugging Face location |
| `HF_HUB_CACHE`      | Hugging Face hub cache location                                      | The standard Hugging Face location |
| `HF_TOKEN`          | Hugging Face access token, for datasets that require one             | None                               |

The datasets can be large, so if your main drive is short on space, point `DATA_ROOT` and the Hugging Face caches somewhere with more room.

### Running

All commands are run from the repository root and load the `.env` file with `--env-file`.

#### **1. Download the datasets**

```bash
uv run --env-file .env python -m aihumanmusic.data.registry
```

#### **2. Extract features and mel spectrograms**

This extracts the librosa features and the mel spectrograms.

```bash
uv run --env-file .env python -m aihumanmusic.extract
```

#### **3. Train the models**

```bash
# Classical models (sklearn, on the librosa features)
uv run --env-file .env python -m aihumanmusic.training

# Complex models (PyTorch, on the spectrograms)
uv run --env-file .env python -m aihumanmusic.training_nn
```

#### **4. Run the dataset probes** (see [Dataset probe](#dataset-probe))

```bash
uv run --env-file .env python -m aihumanmusic.training.dataset_probe
uv run --env-file .env python -m aihumanmusic.training_nn.dataset_probe
```

#### **5. Analysis**

The analysis code lives in `aihumanmusic.analysis`, with a module for each stage:

```bash
uv run --env-file .env python -m aihumanmusic.analysis.features
uv run --env-file .env python -m aihumanmusic.analysis.training
uv run --env-file .env python -m aihumanmusic.analysis.training_nn
```

## License

The code in this repository is released under the [MIT License](LICENSE). The datasets are not included and remain under their own licenses, as noted in [Datasets](#datasets).

## Acknowledgements

Shout out to basedpyright, for being unable to properly find type stubs for pandas and numpy. If no one else is there to drive me insane, I know you will be.

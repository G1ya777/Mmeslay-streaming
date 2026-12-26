# Mmeslay-streaming

**Kabyle speech-to-text: a streaming Zipformer for phones**

> **Claude (Anthropic) was used for the coding in this project.** The scripts, this README and much of the analysis of the results were written with Claude. The training, the evaluation runs and the project decisions were done by the repository owner.

This repository holds the training work for a small **streaming speech recognizer for Kabyle** (Taqbaylit, `kab`): data preparation, training, adaptation to noise, language model, evaluation, and a log of every step, including the ones that did not work. The Android app that uses the model will live in a separate repository.

## Final result

| Set | WER | WER, hyphens as spaces | CER |
|---|---|---|---|
| Dev | 17.73% | 16.23% | 5.82% |
| **Test** | **18.13%** | **16.37%** | **5.59%** |

All choices for this model were made on dev; the test score was measured once, at the end. The scores are for the **int8 models, run by sherpa-onnx, fed 100 ms at a time** as an app would do, with:

| Setting | Value |
|---|---|
| Speech model | Zipformer transducer, about 66 M parameters, 250 tokens |
| Weights | 50% main model + 50% noise-adapted model |
| Chunk / left context | 64 / 256 frames (new text about every 1.28 s) |
| Search | `modified_beam_search`, 4 active paths |
| Language model | 2-layer LSTM trained on Tatoeba, scale 0.2 |
| Silence added at the end | 2 s |
| Speed | Real-time factor 0.032 on a desktop CPU, 2 threads |

A lower-latency version (chunk 32, left context 128, text about every 0.64 s) scores **18.44% WER / 6.10% CER** on dev.

**WER** is the share of words that are wrong, **CER** the share of characters. "Hyphens as spaces" ignores errors that are only about hyphens.

## What the final model is made of

```
English streaming Zipformer (LibriSpeech)
   |  encoder only; decoder and joiner start from scratch
   v
Main model: 163,715 Kabyle clips, each sentence once, 34 epochs
   |  average of epochs 23-34                      dev WER 20.48%
   |-----------------------------.
   |                             v
   |                  Noise adaptation: ~23 h + MUSAN, 10 epochs
   |                  average of epochs 6-10       dev WER 21.78%
   v                             |
Blend of the weights, 50/50  <---'                 dev WER 20.56%
   |  beam search                                  dev WER 19.47%
   |  + Tatoeba language model, scale 0.2          dev WER 18.44%
   |  + chunk 64, left context 256                 dev WER 17.73%
   v
Final model                                       test WER 18.13%
```

## Data

### Speech

| Use | Source | Amount |
|---|---|---|
| Main training | [`taqbaylit/common-voice-scripted-speech-kab-26-huge`](https://huggingface.co/datasets/taqbaylit/common-voice-scripted-speech-kab-26-huge) | 567,727 clips, 1,330 speakers, about 520 h before selection |
| Dev, test and noise adaptation | [`boffire/common-voice-scripted-speech-kab-26`](https://huggingface.co/datasets/boffire/common-voice-scripted-speech-kab-26) | about 23 h of training audio, plus dev and test |
| Background noise | [MUSAN](https://www.openslr.org/17/) | about 109 h of noise, music and speech |

Both Kabyle sets are cleaned versions of Mozilla Common Voice Scripted Speech 26.0.

**Selection for the main training set** (`--source huge`):

1. Remove every clip by a dev or test **speaker**.
2. Remove every clip of a dev or test **sentence** (case, punctuation and hyphens ignored).
3. Keep **each sentence once**. If several people read it, keep the speaker with the smallest share of the whole dataset; if that clip is unusable, try the next one.

Result: **163,715 clips from 885 speakers**. The biggest speaker has 11.4% of them (12.2% in the full dataset).

Lines from the preparation log:

```
266 of 266 dev/test speakers are in taqbaylit/common-voice-scripted-speech-kab-26-huge
567727 clips, removed: {'dev/test speaker': 40402, 'dev/test sentence': 33437}
163717 different sentences left
Kept 163715 clips, one per sentence, from 885 speakers. Biggest speaker: 11.4% (was 12.2% of the full dataset)
train: 163715 clips, 156.5 h, 885 speakers; dropped: none
250 tokens from 90619 distinct words
64 tokens with a hyphen: -d -t - -nne -nni -iyi -a -as -is -tt -nwen -ik -nsen ▁d- -k ▁d-t -asen d- t-id- ▁as- ▁k- -ya -iw -ten -aɣ -it -tent ▁tt- -inu ▁asen- ▁ten-t -i -s -in -ak ▁ak- -id ▁aɣ- ▁tent-t ▁iyi-t -t-id ▁asent- ▁iyi- -itt ten-id- ▁kem- ▁awen- ▁d-i ▁d-ye -tt-id ▁kent- ent-id- -agi ent-id -ten-id ▁ken- ▁iyi-d- ▁ten- -iten -awen -yi -im ▁tent- ▁awent-
dev: 3001 clips, 3.0 h, 133 speakers; dropped: none
test: 3183 clips, 3.1 h, 133 speakers; dropped: none
```

**Text normalization** (`normalize` in `prepare_kabyle.py`): lower case; look-alike characters become the standard Kabyle letters (ε to ɛ, γ to ɣ, ...); foreign accents are removed; punctuation is dropped; sentences with digits or non-Latin letters are dropped. Hyphens inside words are kept. Clips must be 1 to 20 s long.

### Text for the language model

[Tatoeba](https://tatoeba.org/en/downloads) Kabyle sentences, filtered by `filter_tatoeba.py`:

1. look-alike characters corrected;
2. [GlotLID v3](https://huggingface.co/cis-lmu/glotlid) must say `kab_Latn` with a score of at least 0.95;
3. exact duplicates removed;
4. sentences close to a dev or test sentence removed (60% or more of their 3-letter sequences in common, or containing 90% of a held-out sentence of 4+ words);
5. sentences close to one already kept removed (70% or more in common).

| | Sentences |
|---|---|
| Read | 794,107 |
| Characters corrected | 25,393 |
| Removed: not Kabyle enough | 2,316 |
| Removed: digits or foreign letters | 1,874 |
| Removed: duplicate | 8,642 |
| Removed: close to a dev/test sentence | 10,824 |
| Removed: close to a kept sentence | 291,417 |
| **Kept** | **479,034** |
| Kept, with a hyphen | 259,957 |

## Steps and results

All WER and CER in this section are on the **dev set**, with int8 models. Unless stated otherwise: greedy search, chunk 32, left context 128.

### 1. The vocabulary

The first version used 500 BPE tokens trained on the sentences. It had two problems:

- long words and names took up tokens of their own (`▁takeṛṛust`, `▁yidir`, `▁lezzayer`), because Common Voice repeats them so often;
- `-` could only be a token by itself, although hyphens carry a lot of Kabyle grammar (`yenna-d`, `axxam-nni`).

Changes:

| | Before | After |
|---|---|---|
| Size | 500 | 250 |
| Trained on | sentences | list of distinct words, each counted once |
| Hyphen | always split off | allowed inside tokens (`split_by_unicode_script=False`) |
| Longest token | no limit | 7 characters |

`axxam-nni` went from `▁axxam` `-` `nni` to pieces ending in `-nni`. A smaller size alone was not enough: with 200 tokens, `▁sami` and `▁yidir` were still in the vocabulary. In tests on Common Voice prompts, 45 to 49 of the 250 tokens contained a hyphen.

The 0.9x / 1.1x speed-changed copies of the training data were removed at the same time.

### 2. First run on ~23 hours

15 epochs, about 3 minutes each. Dev loss:

| After epoch | 0 | 1 | 5 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|
| Dev loss | 6.467 | 0.770 | 0.293 | **0.2301** | 0.2321 | 0.2308 | 0.2302 |

It levelled off at epoch 11. Its WER and CER were **worse than those of the earlier 500-token version** with speed copies, although its loss was lower.

**Lesson:** losses of models with different vocabularies cannot be compared. Only WER and CER can. This run is not part of the final model.

### 3. Main model on 163,715 clips

Same recipe, from the English encoder. Base learning rate 0.02, 400 s of audio per batch (about 1,439 batches per epoch), SpecAugment on, about 18 minutes per epoch. It was trained in three parts (epochs 1-15, 16-25, 26-34) with the `resume` command, which continues the learning-rate schedule.

| Model | WER | WER, hyphens as spaces | CER |
|---|---|---|---|
| Epoch 15, average of 3 | 24.02% | 22.09% | 8.00% |
| Epoch 25, average of 3 | 22.01% | 20.05% | 7.22% |
| **Epoch 34, average of 12** | **20.48%** | **18.59%** | **6.64%** |

- From epoch 25 to 34 the training loss kept falling (0.165 to 0.149) while the dev loss stayed flat (0.169 to 0.165): the model had started to memorize, so training was stopped.
- WER still improved while the dev loss was flat. How much came from the extra epochs and how much from the longer average was not measured separately.
- Averaging lowered the dev loss from 0.165 (epoch 34 alone) to 0.148.
- The dev loss is noisy, because the model picks a random chunk size for every batch, also during validation.

<details>
<summary>Loss after every epoch</summary>

Training loss is icefall's running average near the end of the epoch.

| Epoch | Training loss | Dev loss |
|---|---|---|
| 1 | 0.3771 | 0.2942 |
| 2 | 0.3138 | 0.2468 |
| 3 | 0.2894 | 0.2291 |
| 4 | 0.2769 | 0.2237 |
| 5 | 0.2661 | 0.2142 |
| 6 | 0.2547 | 0.2063 |
| 7 | 0.2473 | 0.2021 |
| 8 | 0.2364 | 0.1985 |
| 9 | 0.2302 | 0.1927 |
| 10 | 0.2242 | 0.1913 |
| 11 | 0.2180 | 0.1872 |
| 12 | 0.2131 | 0.1842 |
| 13 | 0.2073 | 0.1842 |
| 14 | 0.2017 | 0.1824 |
| 15 | 0.1977 | 0.1787 |
| 16 | 0.1944 | 0.1707 |
| 17 | 0.1897 | 0.1746 |
| 18 | 0.1864 | 0.1711 |
| 19 | 0.1828 | 0.1713 |
| 20 | 0.1787 | 0.1684 |
| 21 | 0.1781 | 0.1666 |
| 22 | 0.1741 | 0.1645 |
| 23 | 0.1731 | 0.1644 |
| 24 | 0.1687 | 0.1623 |
| 25 | 0.1653 | 0.1685 |
| 26 | 0.1659 | 0.1674 |
| 27 | 0.1628 | 0.1647 |
| 28 | 0.1603 | 0.1698 |
| 29 | 0.1576 | 0.1649 |
| 30 | 0.1569 | 0.1612 |
| 31 | 0.1539 | 0.1672 |
| 32 | 0.1519 | 0.1675 |
| 33 | 0.1529 | 0.1684 |
| 34 | 0.1492 | 0.1654 |

</details>

### 4. Adaptation to noise

Started from the full 12-epoch average (encoder, decoder and joiner), with the same 250 tokens, on the ~23 h set. MUSAN was mixed into half of the clips on the fly, with the speech 10 to 20 dB louder than the noise. Base learning rate 0.002, 10 epochs, no loss warm-up.

| After epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Dev loss | 0.148 | 0.154 | 0.149 | 0.152 | 0.155 | 0.156 | 0.156 |

| Model | WER | WER, hyphens as spaces | CER |
|---|---|---|---|
| Before | 20.48% | 18.59% | 6.64% |
| After (epoch 10, average of 5) | 21.78% | 19.80% | 7.38% |

It got **worse on clean speech**. A likely reason is that it saw only 23 hours again and again after learning from about 150, but this was not tested separately from the noise.

### 5. Blending the two models

The weights of the two models were mixed (`adapt-mix`), without any training:

| Share of the noise-adapted model | WER | CER |
|---|---|---|
| 0 | 20.48% | 6.64% |
| 0.2 | 20.32% | 6.66% |
| 0.35 | 20.50% | 6.69% |
| **0.5** | 20.56% | 6.76% |
| 1 | 21.78% | 7.38% |

Up to 0.5, clean accuracy is practically unchanged. 0.5 was chosen to keep as much of the noise training as possible. **The benefit in noisy conditions has not been measured yet.**

### 6. Language model

LSTM, 2 layers of 512, dropout 0.2, on the same 250 tokens, trained only on the filtered Tatoeba text. The best epoch on the dev sentences is kept. Dev perplexity went from 10.94 after epoch 1 to **8.64** per token at epoch 20.

Best epoch: 20. Dev perplexity: 8.64 per token, 588 per word.

<details>
<summary>Loss after every epoch</summary>

| Epoch | Learning rate | Training loss | Dev loss | Dev perplexity |
|---|---|---|---|---|
| 1 | 0.002 | 2.4776 | 2.3921 | 10.94 |
| 2 | 0.002 | 2.0591 | 2.3109 | 10.08 |
| 3 | 0.002 | 1.9960 | 2.2830 | 9.81 |
| 4 | 0.002 | 1.9627 | 2.2634 | 9.62 |
| 5 | 0.002 | 1.9416 | 2.2521 | 9.51 |
| 6 | 0.002 | 1.9259 | 2.2343 | 9.34 |
| 7 | 0.002 | 1.9144 | 2.2172 | 9.18 |
| 8 | 0.002 | 1.9047 | 2.2288 | 9.29 |
| 9 | 0.001 | 1.8642 | 2.1987 | 9.01 |
| 10 | 0.001 | 1.8494 | 2.1907 | 8.94 |
| 11 | 0.001 | 1.8429 | 2.1867 | 8.91 |
| 12 | 0.001 | 1.8361 | 2.1867 | 8.91 |
| 13 | 0.0005 | 1.8158 | 2.1722 | 8.78 |
| 14 | 0.0005 | 1.8080 | 2.1729 | 8.78 |
| 15 | 0.00025 | 1.7967 | 2.1672 | 8.73 |
| 16 | 0.00025 | 1.7927 | 2.1648 | 8.71 |
| 17 | 0.00025 | 1.7896 | 2.1639 | 8.71 |
| 18 | 0.00025 | 1.7878 | 2.1616 | 8.68 |
| 19 | 0.00025 | 1.7856 | 2.1603 | 8.67 |
| 20 | 0.00025 | 1.7840 | 2.1565 | 8.64 |
| 21 | 0.00025 | 1.7823 | 2.1615 | 8.68 |
| 22 | 0.000125 | 1.7771 | 2.1566 | 8.64 |
| 23 | 6.25e-05 | 1.7733 | 2.1565 | 8.64 |

</details>

Effect on the 50/50 blend, on the full dev set:

| Search | LM scale | WER | WER, hyphens as spaces | CER |
|---|---|---|---|---|
| Greedy | none | 20.56% | | 6.76% |
| Beam | 0 | 19.47% | 17.76% | 6.30% |
| Beam | 0.1 | 18.93% | 17.21% | 6.17% |
| **Beam** | **0.2** | **18.44%** | **16.78%** | **6.10%** |
| Beam | 0.3 | 18.56% | 16.93% | 6.40% |
| Beam | 0.4 | 18.92% | 17.34% | 6.72% |
| Beam | 0.5 | 19.71% | 18.08% | 7.38% |
| Beam | 0.6 | 20.62% | 18.91% | 8.24% |
| Beam | 0.7 | 21.97% | 20.21% | 9.29% |

Beam search gave about 1.1 points and the language model another 1.0. Above 0.3 it starts to replace what was really said. An earlier check on 500 dev clips with the main model also favoured the LM: 18.65% without, 17.98% at 0.2.

The training transcripts were deliberately **not** added to the LM text, to keep the comparison with dev and test clean.

### 7. Chunk size

Same blend and language model, scale 0.2:

| Chunk | Left context | New text every | WER | WER, hyphens as spaces | CER |
|---|---|---|---|---|---|
| 32 | 128 | 0.64 s | 18.44% | 16.78% | 6.10% |
| 32 | 256 | 0.64 s | 18.49% | 16.84% | 6.13% |
| **64** | **256** | **1.28 s** | **17.73%** | **16.23%** | **5.82%** |

More left context alone does not help; hearing more of what comes next does. With chunk 64, evaluation and app must add about 2 s of silence at the end, or the last words can be lost.

### 8. Final test

Chunk 64, left context 256, beam search, LM scale 0.2: **WER 18.13%, WER with hyphens as spaces 16.37%, CER 5.59%.**

### Every score found in the logs

Generated from `results/wer_logs/`. File names say which model and setting were used.

| Log | WER | WER, hyphens as spaces | CER |
|---|---|---|---|
| `wer_TEST_final.log` | 18.13% | 16.37% | 5.59% |
| `wer_dev_adapt.log` | 21.78% | 19.80% | 7.38% |
| `wer_dev_huge_avg3.log` | 24.02% | 22.09% | 8.00% |
| `wer_dev_huge_e25_avg3.log` | 22.01% | 20.05% | 7.22% |
| `wer_dev_huge_e34_avg12.log` | 20.48% | 18.59% | 6.64% |
| `wer_dev_mix0.2.log` | 20.32% | 18.48% | 6.66% |
| `wer_dev_mix0.35.log` | 20.50% | 18.62% | 6.69% |
| `wer_dev_mix0.5.log` | 20.56% | 18.70% | 6.76% |
| `wer_dev_mix0.5_c32_l256.log` | 18.49% | 16.84% | 6.13% |
| `wer_dev_mix0.5_c64_l256.log` | 17.73% | 16.23% | 5.82% |
| `wer_dev_mix0.5_lm_0.1.log` | 18.93% | 17.21% | 6.17% |
| `wer_dev_mix0.5_lm_0.2.log` | 18.44% | 16.78% | 6.10% |
| `wer_dev_mix0.5_lm_0.3.log` | 18.56% | 16.93% | 6.40% |
| `wer_dev_mix0.5_lm_0.4.log` | 18.92% | 17.34% | 6.72% |
| `wer_dev_mix0.5_lm_0.5.log` | 19.71% | 18.08% | 7.38% |
| `wer_dev_mix0.5_lm_0.6.log` | 20.62% | 18.91% | 8.24% |
| `wer_dev_mix0.5_lm_0.7.log` | 21.97% | 20.21% | 9.29% |
| `wer_dev_mix0.5_lm_0.log` | 19.47% | 17.76% | 6.30% |

## Limits

- **Read speech only.** All scores are on Common Voice sentences read aloud. Conversation will be harder.
- **Noise is unmeasured.** Dev and test are clean, so they say nothing about the effect of the MUSAN training.
- **Similar sentences.** The speech training data contains no dev/test speaker and no identical sentence, but sentences that differ by a word form (`tḥemmleḍ` / `tḥemmlem`) may remain, which can make the scores slightly optimistic. The language model text was filtered more strictly.
- **Small differences** of 0.1 to 0.2 points between models should be treated as equal.
- **Numbers** written as digits were removed from the data, so the model only writes words.

## Repeating the work

Linux x86_64, an NVIDIA GPU, conda. Put your own path where needed.

**Environment**

```bash
conda create -n kabyle python=3.10 git -y
conda activate kabyle
pip install -r requirements_kabyle.txt
K2=$(curl -sL https://k2-fsa.github.io/k2/cuda.html | grep -o 'https[^"]*cuda12\.1\.torch2\.4\.1-cp310[^"]*\.whl' | head -1)
pip install "$K2"
pip install fasttext-wheel scipy        # for filter_tatoeba.py
bash run_kabyle.sh setup                # icefall at commit bd32d39 + English checkpoint
```

**Main model**

```bash
export SOURCE=huge
bash run_kabyle.sh prepare
EPOCHS=34 bash run_kabyle.sh train
EPOCHS=34 AVG=12 bash run_kabyle.sh export
bash run_kabyle.sh evaluate --cuts data_huge/fbank/kab_cuts_dev.jsonl.gz
unset SOURCE
```

**Noise adaptation and blend**

```bash
bash run_kabyle.sh musan                               # ~11 GB download
OMP_NUM_THREADS=1 bash run_kabyle.sh adapt-prepare
bash run_kabyle.sh adapt
CHUNK=64 LEFT=256 MIX_OUT=$PWD/android_model_mix0.5_c64_l256 bash run_kabyle.sh adapt-mix 0.5
```

**Language model**

```bash
D=work/icefall/egs/librispeech/ASR/data_huge
python filter_tatoeba.py --out-dir data_tatoeba \
  --heldout $D/fbank/kab_cuts_dev.jsonl.gz $D/fbank/kab_cuts_test.jsonl.gz
python train_lm.py --train data_tatoeba/sentences.txt --dev $D/fbank/kab_cuts_dev.jsonl.gz \
  --bpe-model $D/lang_bpe_250/bpe.model --out-dir lm_kab
```

**Final evaluation** (test set; add `--cuts data_huge/fbank/kab_cuts_dev.jsonl.gz` for dev)

```bash
OUT=$PWD/android_model_mix0.5_c64_l256 bash run_kabyle.sh adapt-evaluate \
  --method modified_beam_search --lm $PWD/lm_kab/lm.int8.onnx --lm-scale 0.2 --tail-seconds 2
```

Seeds are fixed (42), but GPU training is not bit-for-bit repeatable, so expect close results rather than identical ones. The Hugging Face datasets and the weekly Tatoeba export can change over time; `configs/` has the checksums of the files that were used.

## Files

| Path | What it is |
|---|---|
| `run_kabyle.sh` | Runs every speech step: setup, prepare, train, resume, export, evaluate, adapt, blend |
| `prepare_kabyle.py` | Text normalization, data selection, vocabulary, features |
| `prepare_musan.py` | Downloads MUSAN and computes its features |
| `evaluate_int8.py` | WER and CER of the exported model, with an optional LM |
| `filter_tatoeba.py` | Cleans and filters the Tatoeba text |
| `train_lm.py` | Trains the language model and exports it for sherpa-onnx |
| `requirements_kabyle.txt` | Exact package versions |
| `configs/` | Vocabulary, run settings, package list, checksums, blend recipe |
| `results/wer_logs/` | Output of every evaluation |
| `results/curves/` | Training curves as CSV |
| `results/data_logs/` | Output of the preparation and LM steps |

The models are too large for a normal Git repository, so they are meant to be attached to a GitHub release.

## Using the model with sherpa-onnx

Files: `encoder.int8.onnx`, `decoder.onnx`, `joiner.int8.onnx`, `tokens.txt` and `lm.int8.onnx`. Input: 16 kHz mono.

```kotlin
decodingMethod = "modified_beam_search",
maxActivePaths = 4,
lmConfig = OnlineLMConfig(model = "path/to/lm.int8.onnx", scale = 0.2f),
```

Set the scale explicitly: the Kotlin default is 0.5, which is worse here.

## Credits

### Data

| Source | Used for | Licence |
|---|---|---|
| [Mozilla Common Voice](https://commonvoice.mozilla.org/) Scripted Speech 26.0, Kabyle, and everyone who recorded and validated clips | All Kabyle speech | CC0 1.0 |
| [`taqbaylit/common-voice-scripted-speech-kab-26-huge`](https://huggingface.co/datasets/taqbaylit/common-voice-scripted-speech-kab-26-huge) | Cleaned and filtered Common Voice, main training set | CC0 1.0 |
| [`boffire/common-voice-scripted-speech-kab-26`](https://huggingface.co/datasets/boffire/common-voice-scripted-speech-kab-26) (Athmane Mokraoui) | Dev and test sets, adaptation data | See the dataset page |
| [Tatoeba](https://tatoeba.org) and its Kabyle contributors | Language model text | CC BY 2.0 FR |
| [MUSAN](https://www.openslr.org/17/) (Snyder, Chen, Povey) | Background noise | CC BY 4.0 |
| [LibriSpeech](https://www.openslr.org/12/) (Panayotov, Chen, Povey, Khudanpur) | Training data of the English checkpoint | CC BY 4.0 |

Changes made to the Tatoeba text: characters corrected, sentences filtered and lower-cased, punctuation removed. MUSAN was mixed into speech at random levels.

### Models and software

- [English streaming Zipformer checkpoint](https://huggingface.co/Zengwei/icefall-asr-librispeech-streaming-zipformer-2023-05-17) by Zengwei Yao
- [icefall](https://github.com/k2-fsa/icefall), [k2](https://github.com/k2-fsa/k2), [lhotse](https://github.com/lhotse-speech/lhotse) and [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). `run_kabyle.sh` makes a modified copy of icefall's `finetune.py` (Apache 2.0) on your computer.
- [GlotLID v3](https://huggingface.co/cis-lmu/glotlid) (Apache 2.0), [SentencePiece](https://github.com/google/sentencepiece), [fastText](https://github.com/facebookresearch/fastText), PyTorch and ONNX Runtime
- [Claude](https://claude.ai) by Anthropic, for the coding

### Papers

- Yao et al., *Zipformer: A faster and better encoder for automatic speech recognition*, ICLR 2024
- Ardila et al., *Common Voice: A Massively-Multilingual Speech Corpus*, LREC 2020
- Panayotov et al., *LibriSpeech: an ASR corpus based on public domain audio books*, ICASSP 2015
- Snyder, Chen and Povey, *MUSAN: A Music, Speech, and Noise Corpus*, arXiv:1510.08484, 2015
- Kargaran et al., *GlotLID: Language Identification for Low-Resource Languages*, Findings of EMNLP 2023
- Park et al., *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition*, Interspeech 2019

<div align="center">

  <img width="300" alt="MIPPIA Logo" src="https://github.com/user-attachments/assets/bc77c131-f5ee-449d-a438-60838917906a" />

  <br>

  <h1>Singable Lyric Similarity</h1>
  <h3>Lyrics Are Meant to Be Sung: Modeling Singable Similarity for <br> Cover Song Identification with Lyrics</h3>

  <br>

</div>

<img alt="Singable similarity" src="docs/figure1_singable_similarity.png" />

Official PyTorch implementation of **singable similarity** for **cross-lingual lyric retrieval**.
This repository contains inference, training and evaluation code for finding lyric lines that can be
sung over the same melody, across languages.

Keywords: singable similarity, lyric translation, cover song identification, lyric plagiarism, cross-lingual retrieval

## Abstract
Lyric similarity is commonly modeled through various NLP models, implicitly treating lyrics as
ordinary text. However, lyrics are written to be sung, and their similarity is fundamentally
constrained by singability: whether different sentences can be performed over the same melody.
We reconceptualize lyric similarity as singable similarity and propose a framework that learns
lyric representations grounded in this principle. Our approach leverages lyric translation pairs
that are optimized to fit the same melody, providing natural supervision for learning
sentence-level similarity under singability constraints. We introduce a singability encoder model
that jointly captures semantic content and syllable structure. Evaluated on line-level translated
lyric retrieval and lyric-based cover song identification (CSI), our singability-aware
representations consistently perform well on lyric tasks. These results highlight singability as a
crucial dimension for lyric-based music information retrieval.

<img alt="Framework" src="docs/figure2_framework.png" />

## Contents
  - [Model](#model)
  - [Installation](#installation)
  - [Requirements](#requirements)
  - [Download Checkpoints](#download-checkpoints)
  - [Usage Inference](#usage-inference)
  - [Usage Training](#usage-training)
  - [Usage Evaluation](#usage-evaluation)
  - [License](#license)


## Model

SingEnc maps one lyric line to one unit vector. The singable similarity of two lines is the cosine
of their vectors. The vector has two blocks:

  - Semantic block: a linear head on a frozen `multilingual-e5-large-instruct` sentence embedding.
  - Phoneme block: a bidirectional GRU over the IPA phonemes of the line. It takes the place of the
    syllable embedding drawn in panel (b) above. No syllable count is given to the model.

A small gate reads the line and sets the weight of each block. Both lines are encoded in the same
way, so identical lines score 1. The model uses text only and covers Korean and English. The
similarity of two songs is the symmetric Chamfer average of their line similarities.

The first public version of this repository (v1) added separate meaning, rhyme and syllable scores.
It is still available with `--model v1`.


## Installation

This repository can be installed simply by cloning the GitHub repository and installing the required dependencies.

```bash
git clone https://github.com/Mippia/singable-lyric-similarity.git
cd singable-lyric-similarity
```


## Requirements
To set up their environment, please run:
```bash
pip install -r requirements.txt
sudo apt-get install espeak-ng     # only for --model v1
```

## Download Checkpoints
To get started, download the pre-trained checkpoints:
```bash
bash scripts/download_checkpoints.sh
```

This fetches `checkpoints/singenc.pt` (8 MB, release v2) and `checkpoints/rhyme_encoder.pt` (6 MB,
release v1, only for `--model v1`). The script names any file that is not in a release yet; without
`singenc.pt`, train the model yourself or use `--model v1`. The `multilingual-e5-large-instruct`
backbone is downloaded by Hugging Face on first run.

## Usage Inference

Retrieve the lyric line that can be sung over the same melody as the query. `singability` is the
score of the model; `semantic` is the cosine of the frozen sentence embeddings, meaning alone.
The lines in `examples/demo_en.txt` were written for this example.

```bash
python inference.py --query "창밖에 비가 내리는 밤이야" --gallery examples/demo_en.txt --topk 3
```

```
Query: "창밖에 비가 내리는 밤이야"  (11 syllables)
Gallery: 12 lines · singability

  rank   score  #syl  lyric
     1   0.725    11  Outside my window the rain falls all night long
     2   0.677    17  It is a night when the rain keeps coming down outside of the window
     3   0.444    13  The rain has washed away the dust from the parking lot
```

Scoring meaning alone puts first a line that says the same thing in 17 syllables:

```bash
python inference.py --query "창밖에 비가 내리는 밤이야" --gallery examples/demo_en.txt --topk 3 --score semantic
```

```
Query: "창밖에 비가 내리는 밤이야"  (11 syllables)
Gallery: 12 lines · semantic

  rank   score  #syl  lyric
     1   0.906    17  It is a night when the rain keeps coming down outside of the window
     2   0.902    11  Outside my window the rain falls all night long
     3   0.846     3  Rain tonight
```

`--gallery` takes a `.txt` file with one lyric line per row, or a directory of such files.

To score two given lines, or two songs with one lyric line per row:

```bash
python compare.py --a "창밖에 비가 내리는 밤이야" --b "Outside my window the rain falls all night long"
python compare.py --song_a song_ko.txt --song_b song_en.txt
```

## Usage Training

Training data is a JSON-lines file of line pairs that are sung to the same melody, with `src` in
Korean and `tgt` in English. The lyrics we trained on are not included.

```
{"src": "창밖에 비가 내리는 밤이야", "tgt": "Outside my window the rain falls all night long"}
```

```bash
python train.py --train train.jsonl --dev dev.jsonl --out checkpoints/singenc.pt
```

## Usage Evaluation

```bash
python -m evaluation.line_matching --test test.jsonl     # cross-lingual line matching: mAP, R@1/5/10
python -m evaluation.cover_song --songs songs.json       # cover song identification: mAP, MR1
python -m evaluation.lyric_source --gt gt.json --gt_seg gt_seg.json --asr_seg asr_seg.json
```

The last one repeats cover song identification with the lyric lines from three sources: ground
truth, a segmentation model, and speech recognition. Input formats are described at the top of
each script.

## License
Private research code. Not for redistribution.

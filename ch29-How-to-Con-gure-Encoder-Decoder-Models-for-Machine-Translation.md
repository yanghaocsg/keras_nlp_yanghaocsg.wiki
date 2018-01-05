# ch29 How to Configure Encoder-Decoder Models for Machine Translation

The encoder-decoder architecture for recurrent neural networks is achieving state-of-the-art
results on standard machine translation benchmarks and is being used in the heart of industrial
translation services. The model is simple, but given the large amount of data required to train it,
tuning the myriad of design decisions in the model in order get top performance on your problem
can be practically intractable. Thankfully, research scientists have used Google-scale hardware
to do this work for us and provide a set of heuristics for how to congure the encoder-decoder
model for neural machine translation and for sequence prediction generally.

In this chapter, you will discover the details of how to best congure an encoder-decoder
recurrent neural network for neural machine translation and other natural language processing
tasks. After reading this chapter, you will know:
- The Google study that investigated each model design decision in the encoder-decoder
model to isolate their eects.
- The results and recommendations for design decisions like word embeddings, encoder and
decoder depth, and attention mechanisms.
- A set of base model design decisions that can be used as a starting point on your own
sequence-to-sequence projects.

# 29.1 Encoder-Decoder Model for Neural Machine Translation

The Encoder-Decoder architecture for recurrent neural networks is displacing classical phrase-
based statistical machine translation systems for state-of-the-art results. As evidence, by their
2016 paper Google's Neural Machine Translation System: Bridging the Gap between Human
and Machine Translation, Google now uses the approach in their core of their Google Translate
service.

A problem with this architecture is that the models are large, in turn requiring very large
datasets on which to train. This has the eect of model training taking days or weeks and requiring computational resources that are generally very expensive. As such, little work has
been done on the impact of dierent design choices on the model and their impact on model
skill. This problem is addressed explicitly by Denny Britz, et al. in their 2017 paper Massive
Exploration of Neural Machine Translation Architectures. In the paper, they design a baseline
model for a standard English-to-German translation task and enumerate a suite of dierent
model design choices and describe their impact on the skill of the model. They claim that
the complete set of experiments consumed more than 250,000 GPU compute hours, which is
impressive, to say the least.

We report empirical results and variance numbers for several hundred experimental
runs, corresponding to over 250,000 GPU hours on the standard WMT English
to German translation task. Our experiments lead to novel insights and practical
advice for building and extending NMT architectures.[Massive Exploration of Neural Machine Translation Architectures, 2017.]()

# 29.2 Baseline Model
We can start-off by describing the baseline model used as the starting point for all experiments.
A baseline model configuration was chosen such that the model would perform reasonably well
on the translation task.
- Embedding: 512-dimensions.
- RNN Cell: Gated Recurrent Unit or GRU.
- Encoder: Bidirectional.
- Encoder Depth: 2-layers (1 layer in each direction).
- Decoder Depth: 2-layers.
- Attention: Bahdanau-style.
- Optimizer: Adam.
- Dropout: 20% on input.

Each experiment started with the baseline model and varied one element in an attempt to
isolate the impact of the design decision on the model skill, in this case, BLEU scores.


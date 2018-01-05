29.2 Baseline Model
We can start-o by describing the baseline model used as the starting point for all experiments.
A baseline model conguration was chosen such that the model would perform reasonably well
on the translation task.
- Embedding: 512-dimensions.
- RNN Cell: Gated Recurrent Unit or GRU.
- Encoder: Bidirectional.
- Encoder Depth: 2-layers (1 layer in each direction).
- Decoder Depth: 2-layers.
- Attention: Bahdanau-style.
- Optimizer: Adam.
- Dropout: 20% on input.

# 29.3 Word Embedding Size
A word-embedding is used to represent words input to the encoder. This is a distributed
representation where each word is mapped to a xed-sized vector of continuous values. The
benet of this approach is that dierent words with similar meaning will have a similar
representation. This distributed representation is often learned while tting the model on the
training data. The embedding size denes the length of the vectors used to represent words. It
is generally believed that a larger dimensionality will result in a more expressive representation,
and in turn, better skill. Interestingly, the results show that the largest size tested did achieve
the best results, but the benet of increasing the size was minor overall.
[results show] that 2048-dimensional embeddings yielded the overall best result, they
only did so by a small margin. Even small 128-dimensional embeddings performed
surprisingly well, while converging almost twice as quickly.[Massive Exploration of Neural Machine Translation Architectures, 2017.]()

Recommendation: Start with a small embedding, such as 128, perhaps increase the size
later for a minor lift in skill.

# 29.4 RNN Cell Type
There are generally three types of recurrent neural network cells that are commonly used:
- Simple RNN.
- Long Short-Term Memory or LSTM.
- Gated Recurrent Unit or GRU.

The LSTM was developed to address the vanishing gradient problem of the Simple RNN
that limited the training of deep RNNs. The GRU was developed in an attempt to simplify the
LSTM. Results showed that both the GRU and LSTM were signicantly better than the Simple
RNN, but the LSTM was generally better overall.

In our experiments, LSTM cells consistently outperformed GRU cells[| Massive Exploration of Neural Machine Translation Architectures, 2017.]()

Recommendation: Use LSTM RNN units in your model.

# 29.5 Encoder-Decoder Depth
Generally, deeper networks are believed to achieve better performance than shallow networks.
The key is to nd a balance between network depth, model skill, and training time. This is
because we generally do not have innite resources to train very deep networks if the benet
to skill is minor. The authors explore the depth of both the encoder and decoder models and
the impact on model skill. When it comes to encoders, it was found that depth did not have
a dramatic impact on skill and more surprisingly, a 1-layer bidirectional model performs only
slightly better than a 4-layer bidirectional conguration. A two-layer bidirectional encoder
performed slightly better than other congurations tested.

We found no clear evidence that encoder depth beyond two layers is necessary.[| Massive Exploration of Neural Machine Translation Architectures, 2017.]()

Recommendation: Use a 1-layer bidirectional encoder and extend to 2 bidirectional layers
for a small lift in skill.

A similar story was seen when it came to decoders. The skill between decoders with 1, 2,
and 4 layers was dierent by a small amount where a 4-layer decoder was slightly better. An
8-layer decoder did not converge under the test conditions.

On the decoder side, deeper models outperformed shallower ones by a small margin.[| Massive Exploration of Neural Machine Translation Architectures, 2017.]()

Recommendation: Use a 1-layer decoder as a starting point and use a 4-layer decoder for
better results.

# 29.6 Direction of Encoder Input
The order of the sequence of source text can be provided to the encoder a number of ways:
- Forward or as-normal.
- Reversed.
- Both forward and reversed at the same time.

The authors explored the impact of the order of the input sequence on model skill comparing
various unidirectional and bidirectional congurations. Generally, they conrmed previous
ndings that a reversed sequence is better than a forward sequence and that bidirectional is
slightly better than a reversed sequence.

... bidirectional encoders generally outperform unidirectional encoders, but not by
a large margin. The encoders with reversed source consistently outperform their
non-reversed counterparts.[| Massive Exploration of Neural Machine Translation Architectures, 2017.]()

Recommendation: Use a reversed order input sequence or move to bidirectional for a
small lift in model skill.

# 29.7 Attention Mechanism

A problem with the naive Encoder-Decoder model is that the encoder maps the input to a
xed-length internal representation from which the decoder must produce the entire output
sequence. Attention is an improvement to the model that allows the decoder to pay attention
to dierent words in the input sequence as it outputs each word in the output sequence. The
authors look at a few variations on simple attention mechanisms. The results show that having
attention results in dramatically better performance than not having attention.
While we did expect the attention-based models to signicantly outperform those
without an attention mechanism, we were surprised by just how poorly the [no
attention] models fared.[| Massive Exploration of Neural Machine Translation Architectures, 2017.]()

The simple weighted average style attention described by Bahdanau, et al. in their 2015
paper Neural machine translation by jointly learning to align and translate was found to perform
the best.

Recommendation: Use attention and prefer the Bahdanau-style weighted average style
attention.

# 29.8 Inference
It is common in neural machine translation systems to use a beam-search to sample the
probabilities for the words in the sequence output by the model. The wider the beam width, the
more exhaustive the search, and, it is believed, the better the results. The results showed that
a modest beam-width of 3-5 performed the best, which could be improved only very slightly
through the use of length penalties. The authors generally recommend tuning the beam width
on each specic problem.

We found that a well-tuned beam search is crucial to achieving good results, and
that it leads to consistent gains of more than one BLEU point[| Massive Exploration of Neural Machine Translation Architectures, 2017.]()

Recommendation: Start with a greedy search (beam=1) and tune based on your problem.

# 29.9 Final Model
The authors pull together their ndings into a single best model and compare the results of this
model to other well-performing models and state-of-the-art results. The specic congurations
of this model are summarized in the table below, taken from the paper. These parameters may
be taken as a good or best starting point when developing your own encoder-decoder model for
an NLP application.

Figure 29.2: Summary of Model Conguration for the Final NMT Model. Taken from Massive
Exploration of Neural Machine Translation Architectures.

The results of the system were shown to be impressive and achieve skill close to state-of-the-art
with a simpler model, which was not the goal of the paper.

... we do show that through careful hyperparameter tuning and good initialization,
it is possible to achieve state-of-the-art performance on standard WMT benchmarks[| Massive Exploration of Neural Machine Translation Architectures, 2017.]()

Importantly, the authors provide all of their code as an open source project called tf-seq2seq.
Because two of the authors were members of the Google Brain residency program, their work
was announced on the Google Research blog with the title Introducing tf-seq2seq: An Open
Source Sequence-to-Sequence Framework in TensorFlow, 2017.

# Introducing tf-seq2seq: An Open Source Sequence-to-Sequence Framework in TensorFlow,
2017.
https://research.googleblog.com/2017/04/introducing-tf-seq2seq-open-source.
html
- tf-seq2seq: A general-purpose encoder-decoder framework for TensorFlow.
https://github.com/google/seq2seq
- tf-seq2seq Project Documentation.
https://google.github.io/seq2seq/
- tf-seq2seq Tutorial: Neural Machine Translation Background.
https://google.github.io/seq2seq/nmt/
- Neural machine translation by jointly learning to align and translate, 2015.
https://arxiv.org/abs/1409.047329.10 Further Reading
This section provides more resources on the topic if you are looking to go deeper.
- Massive Exploration of Neural Machine Translation Architectures, 2017.
https://arxiv.org/abs/1703.03906
- Denny Britz Homepage.
http://blog.dennybritz.com/
- WildML Blog.
http://www.wildml.com/

# 29.11 Summary
In this chapter, you discovered how to best congure an encoder-decoder recurrent neural
network for neural machine translation and other natural language processing tasks. Specically,
you learned:
- The Google study that investigated each model design decision in the encoder-decoder
model to isolate their eects.
- The results and recommendations for design decisions like word embeddings, encoder and
decoder depth, and attention mechanisms.
- A set of base model design decisioning that can be used as a starting point on your own
sequence to sequence projects
# ch28 What are Encoder-Decoder Models for Neural Machine Translation
The encoder-decoder architecture for recurrent neural networks is the standard neural machine
translation method that rivals and in some cases outperforms classical statistical machine
translation methods. This architecture is very new, having only been pioneered in 2014,
although, has been adopted as the core technology inside Google's translate service. In this
chapter, you will discover the two seminal examples of the encoder-decoder model for neural
machine translation. After reading this chapter, you will know:
- The encoder-decoder recurrent neural network architecture is the core technology inside
Google's translate service.
- The so-called Sutskever model for direct end-to-end machine translation.
- The so-called Cho model that extends the architecture with GRU units and an attention
mechanism.

# 28.1 Encoder-Decoder Architecture for NMT
The Encoder-Decoder architecture with recurrent neural networks has become an eective
and standard approach for both neural machine translation (NMT) and sequence-to-sequence
(seq2seq) prediction in general. The key benets of the approach are the ability to train a single
end-to-end model directly on source and target sentences and the ability to handle variable
length input and output sequences of text. As evidence of the success of the method, the
architecture is the core of the Google translation service.

Our model follows the common sequence-to-sequence learning framework with
attention. It has three components: an encoder network, a decoder network, and an
attention network.[| Google's Neural Machine Translation System: Bridging the Gap between Human and
Machine Translation, 2016]()

In this chapter, we will take a closer look at two dierent research projects that developed
the same Encoder-Decoder architecture at the same time in 2014 and achieved results that put
the spotlight on the approach. They are:
- Sutskever NMT Model
- Cho NMT Model

# 28.2 Sutskever NMT Model
In this section, we will look at the neural machine translation model developed by Ilya Sutskever,
et al. as described in their 2014 paper Sequence to Sequence Learning with Neural Networks.
We will refer to it as the Sutskever NMT Model, for lack of a better name. This is an important
paper as it was one of the rst to introduce the Encoder-Decoder model for machine translation
and more generally sequence-to-sequence learning. It is an important model in the eld of
machine translation as it was one of the rst neural machine translation systems to outperform
a baseline statistical machine learning model on a large translation task.

# 28.2.1 Problem
The model was applied to English to French translation, specically the WMT 2014 translation
task. The translation task was processed one sentence at a time, and an end-of-sequence (<EOS>)
token was added to the end of output sequences during training to signify the end of the
translated sequence. This allowed the model to be capable of predicting variable length output
sequences.

Note that we require that each sentence ends with a special end-of-sentence symbol
<EOS>, which enables the model to dene a distribution over sequences of all possible
lengths.[| Sequence to Sequence Learning with Neural Networks, 2014.]()

The model was trained on a subset of the 12 Million sentences in the dataset, comprised of
348 Million French words and 304 Million English words. This set was chosen because it was
pre-tokenized. The source vocabulary was reduced to the 160,000 most frequent source English
words and 80,000 of the most frequent target French words. All out-of-vocabulary words were
replaced with the UNK token.

## 28.2.2 Model
An Encoder-Decoder architecture was developed where an input sequence was read in entirety
and encoded to a xed-length internal representation. A decoder network then used this internal
representation to output words until the end of sequence token was reached. LSTM networks
were used for both the encoder and decoder.

The idea is to use one LSTM to read the input sequence, one timestep at a time, to
obtain large xed-dimensional vector representation, and then to use another LSTM
to extract the output sequence from that vector [| Sequence to Sequence Learning with Neural Networks, 2014.]()

The nal model was an ensemble of 5 deep learning models. A left-to-right beam search was
used during the inference of the translations.

Figure 28.1: Depiction of Sutskever Encoder-Decoder Model for Text Translation. Taken from
Sequence to Sequence Learning with Neural Networks.

## 28.2.3 Model Conguration
The following provides a summary of the model conguration taken from the paper:
- Input sequences were reversed.
- A 1000-dimensional word embedding layer was used to represent the input words.
- Softmax was used on the output layer.
- The input and output models had 4 layers with 1,000 units per layer.
- The model was t for 7.5 epochs where some learning rate decay was performed.
- A batch-size of 128 sequences was used during training.
- Gradient clipping was used during training to mitigate the chance of gradient explosions.
- Batches were comprised of sentences with roughly the same length to speed-up computation.
The model was t on an 8-GPU machine where each layer was run on a dierent GPU.
Training took 10 days.

The resulting implementation achieved a speed of 6,300 (both English and French)
words per second with a minibatch size of 128. Training took about ten days with
this implementation.| Sequence to Sequence Learning with Neural Networks, 2014]()


28.2.4 Result
The system achieved a BLEU score of 34.81, which is a good score compared to the baseline
score developed with a statistical machine translation system of 33.30. Importantly, this is
the rst example of a neural machine translation system that outperformed a phrase-based
statistical machine translation baseline on a large scale problem.
... we obtained a BLEU score of 34.81 [...] This is by far the best result achieved by
direct translation with large neural networks. For comparison, the BLEU score of
an SMT baseline on this dataset is 33.30[| Sequence to Sequence Learning with Neural Networks, 2014.]()

The final model was used to re-score the list of best translations and improved the score to
36.5 which brings it close to the best result at the time of 37.0.

# 28.3 Cho NMT Model
In this section, we will look at the neural machine translation system described by Kyunghyun
Cho, et al. in their 2014 paper titled Learning Phrase Representations using RNN Encoder-
Decoder for Statistical Machine Translation. We will refer to it as the Cho NMT Model model for
lack of a better name. Importantly, the Cho Model is used only to score candidate translations
and is not used directly for translation like the Sutskever model above. Although extensions to
the work to better diagnose and improve the model do use it directly and alone for translation.

# 28.3.1 Problem
As above, the problem is the English to French translation task from the WMT 2014 workshop.
The source and target vocabulary were limited to the most frequent 15,000 French and English
words which covers 93% of the dataset, and out of vocabulary words were replaced with UNK.

... called RNN Encoder-Decoder that consists of two recurrent neural networks
(RNN). One RNN encodes a sequence of symbols into a xed-length vector representation, and the other decodes the representation into another sequence of
symbols.[| Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine
Translation, 2014.]()


Figure 28.2: Depiction of the Encoder-Decoder architecture. Taken from Learning Phrase
Representations using RNN Encoder-Decoder for Statistical Machine Translation.

The implementation does not use LSTM units; instead, a simpler recurrent neural network
unit is developed called the gated recurrent unit or GRU.

... we also propose a new type of hidden unit that has been motivated by the LSTM
unit but is much simpler to compute and implement.[| Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine
Translation, 2014.]

## 28.3.2 Model Conguration
The following provides a summary of the model conguration taken from the paper:
- A 100-dimensional word embedding was used to represent the input words.
- The encoder and decoder were congured with 1 layer of 1000 GRU units.
- 500 Maxout units pooling 2 inputs were used after the decoder.
- A batch size of 64 sentences was used during training.

The model was trained for approximately 2 days.

# 28.3.3 Extensions
In the paper On the Properties of Neural Machine Translation: Encoder-Decoder Approaches,
Cho, et al. investigate the limitations of their model. They discover that performance degrades
quickly with the increase in the length of input sentences and with the number of words outside
of the vocabulary.

Our analysis revealed that the performance of the neural machine translation suers
signicantly from the length of sentences.[| On the Properties of Neural Machine Translation: Encoder-Decoder Approaches, 2014.]()

They provide a useful graph of the performance of the model as the length of the sentence is
increased that captures the graceful loss in skill with increased diffculty.

Figure 28.3: Loss in model skill with increased sentence length. Taken from On the Properties
of Neural Machine Translation: Encoder-Decoder Approaches.

To address the problem of unknown words, they suggest dramatically increasing the vocabu-
lary of known words during training. They address the problem of sentence length in a follow-up
paper titled Neural Machine Translation by Jointly Learning to Align and Translate in which
they propose the use of an attention mechanism. Instead of encoding the input sentence to a
xed length vector, a fuller representation of the encoded input is kept and the model learns to
use to pay attention to dierent parts of the input for each word output by the decoder.

Each time the proposed model generates a word in a translation, it (soft-)searches
for a set of positions in a source sentence where the most relevant information is
concentrated. The model then predicts a target word based on the context vectors
associated with these source positions and all the previous generated target words.[| Neural Machine Translation by Jointly Learning to Align and Translate, 2015.]()

A wealth of technical details are provided in the paper; for example:
- A similarly configured model is used, although with bidirectional layers.
The data is prepared such that 30,000 of the most common words are kept in the vocabulary.
- The model is rst trained with sentences with a length up to 20 words, then with sentences
with a length up to 50 words.
- A batch size of 80 sentences is used and the model was t for 4-6 epochs.
- A beam search was used during the inference to nd the most likely sequence of words for
each translation.

This time the model takes approximately 5 days to train. The code for this follow-up work
is also made available. As with the Sutskever, the model achieved results within the reach of
classical phrase-based statistical approaches.

Perhaps more importantly, the proposed approach achieved a translation performance
comparable to the existing phrase-based statistical machine translation. It is a
striking result, considering that the proposed architecture, or the whole family of
neural machine translation, has only been proposed as recently as this year. We
believe the architecture proposed here is a promising step toward better machine
translation and a better understanding of natural languages in general.[| Neural Machine Translation by Jointly Learning to Align and Translate, 2015.]()

Kyunghyun Cho is also the author of a 2015 series of posts on the Nvidia developer blog on
the topic of the encoder-decoder architecture for neural machine translation titled Introduction
to Neural Machine Translation with GPUs. The series provides a good introduction to the topic
and the model.

# 28.4 Further Reading
This section provides more resources on the topic if you are looking to go deeper.
- Google's Neural Machine Translation System: Bridging the Gap between Human and
Machine Translation, 2016.
https://arxiv.org/abs/1609.08144
- Sequence to Sequence Learning with Neural Networks, 2014.
https://arxiv.org/abs/1409.3215
- Presentation for Sequence to Sequence Learning with Neural Networks, 2016.
https://www.youtube.com/watch?v=-uyXE7dY5H0
- Ilya Sutskever Homepage.
http://www.cs.toronto.edu/~ilya/
- Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine
Translation, 2014.
https://arxiv.org/abs/1406.1078

- Neural Machine Translation by Jointly Learning to Align and Translate, 2014.
https://arxiv.org/abs/1409.0473
- On the Properties of Neural Machine Translation: Encoder-Decoder Approaches, 2014.
https://arxiv.org/abs/1409.1259
- Kyunghyun Cho Homepage.
http://www.kyunghyuncho.me/
- Introduction to Neural Machine Translation with GPUs, 2015.
https://goo.gl/GmWjvX

# 28.5 Summary
In this chapter, you discovered two examples of the encoder-decoder model for neural machine
translation. Specically, you learned:
- The encoder-decoder recurrent neural network architecture is the core technology inside
Google's translate service.
- The so-called Sutskever model for direct end-to-end machine translation.
- The so-called Cho model that extends the architecture with GRU units and an attention
mechanism.


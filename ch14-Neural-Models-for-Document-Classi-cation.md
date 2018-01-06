# ch14 Neural Models for Document Classification
Text classication describes a general class of problems such as predicting the sentiment of
tweets and movie reviews, as well as classifying email as spam or not. Deep learning methods are
proving very good at text classication, achieving state-of-the-art results on a suite of standard
academic benchmark problems. In this chapter, you will discover some best practices to consider
when developing deep learning models for text classication. After reading this chapter, you
will know:
- The general combination of deep learning methods to consider when starting your text
classication problems.
- The first architecture to try with specic advice on how to congure hyperparameters.
- That deeper networks may be the future of the field in terms of 
exibility and capability.

# 14.1 Overview
This tutorial is divided into the following parts:
1. Word Embeddings + CNN = Text Classication
2. Use a Single Layer CNN Architecture
3. Dial in CNN Hyperparameters
4. Consider Character-Level CNNs
5. Consider Deeper CNNs for Classication

# 14.2 Word Embeddings + CNN = Text Classication
The modus operandi for text classication involves the use of a word embedding for representing
words and a Convolutional Neural Network (CNN) for learning how to discriminate documents
on classication problems. Yoav Goldberg, in his primer on deep learning for natural language
processing, comments that neural networks in general oer better performance than classical
linear classiers, especially when used with pre-trained word embeddings.

The non-linearity of the network, as well as the ability to easily integrate pre-trained
word embeddings, often lead to superior classication accuracy.[| A Primer on Neural Network Models for Natural Language Processing, 2015.]()

He also comments that convolutional neural networks are eective at document classication,
namely because they are able to pick out salient features (e.g. tokens or sequences of tokens) in
a way that is invariant to their position within the input sequences.

Networks with convolutional and pooling layers are useful for classification tasks in
which we expect to nd strong local clues regarding class membership, but these
clues can appear in dierent places in the input. [...] We would like to learn that
certain sequences of words are good indicators of the topic, and do not necessarily
care where they appear in the document. Convolutional and pooling layers allow
the model to learn to nd such local indicators, regardless of their position.[| A Primer on Neural Network Models for Natural Language Processing, 2015.]()

The architecture is therefore comprised of three key pieces:
- Word Embedding: A distributed representation of words where dierent words that
have a similar meaning (based on their usage) also have a similar representation.
- Convolutional Model: A feature extraction model that learns to extract salient features
from documents represented using a word embedding.
- Fully Connected Model: The interpretation of extracted features in terms of a predictive
output.

Yoav Goldberg highlights the CNNs role as a feature extractor model in his book:
... the CNN is in essence a feature-extracting architecture. It does not constitute a
standalone, useful network on its own, but rather is meant to be integrated into a
larger network, and to be trained to work in tandem with it in order to produce an
end result. The CNNs layer's responsibility is to extract meaningful sub-structures
that are useful for the overall prediction task at hand.[| Page 152, Neural Network Methods for Natural Language Processing, 2017.]()

The tying together of these three elements is demonstrated in perhaps one of the most widely
cited examples of the combination, described in the next section.

# 14.3 Use a Single Layer CNN Architecture
You can get good results for document classication with a single layer CNN, perhaps with
differently sized kernels across the lters to allow grouping of word representations at dierent
scales. Yoon Kim in his study of the use of pre-trained word vectors for classication tasks with
Convolutional Neural Networks found that using pre-trained static word vectors does very well.
He suggests that pre-trained word embeddings that were trained on very large text corpora,
such as the freely available Word2Vec vectors trained on 100 billion tokens from Google news
may oer good universal features for use in natural language processing.

Despite little tuning of hyperparameters, a simple CNN with one layer of convolution
performs remarkably well. Our results add to the well-established evidence that
unsupervised pre-training of word vectors is an important ingredient in deep learning
for NLP[| Convolutional Neural Networks for Sentence Classication, 2014.]()

He also discovered that further task-specic tuning of the word vectors oer a small additional
improvement in performance. Kim describes the general approach of using CNN for natural
language processing. Sentences are mapped to embedding vectors and are available as a matrix
input to the model. Convolutions are performed across the input word-wise using dierently
sized kernels, such as 2 or 3 words at a time. The resulting feature maps are then processed
using a max pooling layer to condense or summarize the extracted features.

The architecture is based on the approach used by Ronan Collobert, et al. in their paper
Natural Language Processing (almost) from Scratch, 2011. In it, they develop a single end-to-end
neural network model with convolutional and pooling layers for use across a range of fundamental
natural language processing problems. Kim provides a diagram that helps to see the sampling
of the lters using dierently sized kernels as dierent colors (red and yellow).

Figure 14.1: An example of a CNN Filter and Polling Architecture for Natural Language
Processing. Taken from Convolutional Neural Networks for Sentence Classication.

Usefully, he reports his chosen model conguration, discovered via grid search and used
across a suite of 7 text classication tasks, summarized as follows:
- Transfer function: rectified linear.
- Kernel sizes: 2, 4, 5.
- Number of lters: 100.
- Dropout rate: 0.5.
- Weight regularization (L2): 3.
- Batch Size: 50.
- Update Rule: Adadelta.

These configurations could be used to inspire a starting point for your own experiments.

# 14.4 Dial in CNN Hyperparameters
Some hyperparameters matter more than others when tuning a convolutional neural network on
your document classication problem. Ye Zhang and Byron Wallace performed a sensitivity
analysis into the hyperparameters needed to congure a single layer convolutional neural network
for document classication. The study is motivated by their claim that the models are sensitive
to their conguration.

Unfortunately, a downside to CNN-based models - even simple ones - is that they
require practitioners to specify the exact model architecture to be used and to set
the accompanying hyperparameters. To the uninitiated, making such decisions can
seem like something of a black art because there are many free parameters in the
model.[| A Sensitivity Analysis of (and Practitioners' Guide to) Convolutional Neural Networks for
Sentence Classication, 2015.]()

Their aim was to provide general congurations that can be used for configuring CNNs on
new text classication tasks. They provide a nice depiction of the model architecture and the
decision points for conguring the model, reproduced below.

The study makes a number of useful ndings that could be used as a starting point for
conguring shallow CNN models for text classication. The general ndings were as follows:
- The choice of pre-trained Word2Vec and GloVe embeddings dier from problem to problem,
and both performed better than using one hot encoded word vectors.
- The size of the kernel is important and should be tuned for each problem.
- The number of feature maps is also important and should be tuned.
- The 1-max pooling generally outperformed other types of pooling.
- Dropout has little eect on the model performance.

They go on to provide more specific heuristics, as follows:
- Use Word2Vec or GloVe word embeddings as a starting point and tune them while tting
the model.
- Grid search across dierent kernel sizes to find the optimal configuration for your problem,
in the range 1-10.
- Search the number of lters from 100-600 and explore a dropout of 0.0-0.5 as part of the
same search.
- Explore using tanh, relu, and linear activation functions.
The key caveat is that the ndings are based on empirical results on binary text classication
problems using single sentences as input

# 14.5 Consider Character-Level CNNs
Text documents can be modeled at the character level using convolutional neural networks
that are capable of learning the relevant hierarchical structure of words, sentences, paragraphs,
and more. Xiang Zhang, et al. use a character-based representation of text as input for a
convolutional neural network. The promise of the approach is that all of the labor-intensive
eort required to clean and prepare text could be overcome if a CNN can learn to abstract the
salient details.

... deep ConvNets do not require the knowledge of words, in addition to the conclusion
from previous research that ConvNets do not require the knowledge about the
syntactic or semantic structure of a language. This simplication of engineering could
be crucial for a single system that can work for dierent languages, since characters
always constitute a necessary construct regardless of whether segmentation into
words is possible. Working on only characters also has the advantage that abnormal
character combinations such as misspellings and emoticons may be naturally learnt.[| Character-level Convolutional Networks for Text Classication, 2015.]()

The model reads in one hot encoded characters in a xed-sized alphabet. Encoded characters
are read in blocks or sequences of 1,024 characters. A stack of 6 convolutional layers with
pooling follows, with 3 fully connected layers at the output end of the network in order to make
a prediction.

The model achieves some success, performing better on problems that oer a larger corpus
of text.

... analysis shows that character-level ConvNet is an eective method. [...] how well
our model performs in comparisons depends on many factors, such as dataset size,
whether the texts are curated and choice of alphabet.[| Character-level Convolutional Networks for Text Classication, 2015.]()

Results using an extended version of this approach were pushed to the state-of-the-art in a
follow-up paper covered in the next section.



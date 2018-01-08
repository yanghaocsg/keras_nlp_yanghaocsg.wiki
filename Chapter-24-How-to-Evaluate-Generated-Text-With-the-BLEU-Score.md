# Chapter 24 How to Evaluate Generated Text With the BLEU Score

BLEU, or the Bilingual Evaluation Understudy, is a score for comparing a candidate translation
of text to one or more reference translations. Although developed for translation, it can be used
to evaluate text generated for a suite of natural language processing tasks. In this tutorial, you
will discover the BLEU score for evaluating and scoring candidate text using the NLTK library
in Python. After completing this tutorial, you will know:
- A gentle introduction to the BLEU score and an intuition for what is being calculated.
- How you can calculate BLEU scores in Python using the NLTK library for sentences and
documents.
- How you can use a suite of small examples to develop an intuition for how dierences
between a candidate and reference text impact the final BLEU score.

# 24.1 Tutorial Overview

This tutorial is divided into the following parts:
1. Bilingual Evaluation Understudy Score
2. Calculate BLEU Scores
3. Cumulative and Individual BLEU Scores
4. Worked Examples

# 24.2 Bilingual Evaluation Understudy Score
The Bilingual Evaluation Understudy Score, or BLEU for short, is a metric for evaluating a
generated sentence to a reference sentence. A perfect match results in a score of 1.0, whereas a
perfect mismatch results in a score of 0.0. The score was developed for evaluating the predictions

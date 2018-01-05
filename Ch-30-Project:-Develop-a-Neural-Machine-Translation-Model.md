Machine translation is a challenging task that traditionally involves large statistical models
developed using highly sophisticated linguistic knowledge. Neural machine translation is the
use of deep neural networks for the problem of machine translation. In this tutorial, you will
discover how to develop a neural machine translation system for translating German phrases to
English. After completing this tutorial, you will know:
- How to clean and prepare data ready to train a neural machine translation system.
- How to develop an encoder-decoder model for machine translation.
- How to use a trained model for inference on new input phrases and evaluate the model
skill.

# 30.1 Tutorial Overview
This tutorial is divided into the following parts:
1. German to English Translation Dataset
2. Preparing the Text Data
3. Train Neural Translation Model
4. Evaluate Neural Translation Model

# 30.2 German to English Translation Dataset
In this tutorial, we will use a dataset of German to English terms used as the basis for 
ashcards
for language learning. The dataset is available from the ManyThings.org website, with examples
drawn from the Tatoeba Project. The dataset is comprised of German phrases and their English
counterparts and is intended to be used with the Anki 
ashcard software.

- Download the English-German pairs dataset.
http://www.manythings.org/anki/deu-eng.zip

Download the dataset to your current working directory and decompress it; for example:
You will have a le called deu.txt that contains 152,820 pairs of English to German phases,
one pair per line with a tab separating the language. For example, the rst 5 lines of the le
look as follows:


We will frame the prediction problem as given a sequence of words in German as input,
translate or predict the sequence of words in English. The model we will develop will be suitable
for some beginner German phrases.


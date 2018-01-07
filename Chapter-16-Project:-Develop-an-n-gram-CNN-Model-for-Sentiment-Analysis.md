# Chapter 16 Project: Develop an n-gram CNN Model for Sentiment Analysis
A standard deep learning model for text classication and sentiment analysis uses a word
embedding layer and one-dimensional convolutional neural network. The model can be expanded
by using multiple parallel convolutional neural networks that read the source document using
dierent kernel sizes. This, in eect, creates a multichannel convolutional neural network for
text that reads text with dierent n-gram sizes (groups of words). In this tutorial, you will
discover how to develop a multichannel convolutional neural network for sentiment prediction
on text movie review data. After completing this tutorial, you will know:
- How to prepare movie review text data for modeling.
- How to develop a multichannel convolutional neural network for text in Keras.
- How to evaluate a t model on unseen movie review data.

# 16.1 Tutorial Overview

This tutorial is divided into the following parts:
1. Movie Review Dataset.
2. Data Preparation.
3. Develop Multichannel Model.
4. Evaluate Model.

# 16.2 Movie Review Dataset
In this tutorial, we will use the Movie Review Dataset. This dataset designed for sentiment
analysis was described previously in Chapter 9. You can download the dataset from here:

- Movie Review Polarity Dataset (review polarity.tar.gz, 3MB).
http://www.cs.cornell.edu/people/pabo/movie-review-data/review_polarity.tar.gz

After unzipping the le, you will have a directory called txt sentoken with two sub-
directories containing the text neg and pos for negative and positive reviews. Reviews are stored
one per le with a naming convention cv000 to cv999 for each of neg and pos.

# 16.3 Data Preparation
Note: The preparation of the movie review dataset was rst described in Chapter 9. In this
section, we will look at 3 things:
1. Separation of data into training and test sets.
2. Loading and cleaning the data to remove punctuation and numbers.
3. Clean All Reviews and Save.

# 16.3.1 Split into Train and Test Sets

We are pretending that we are developing a system that can predict the sentiment of a textual
movie review as either positive or negative. This means that after the model is developed, we
will need to make predictions on new textual reviews. This will require all of the same data
preparation to be performed on those new reviews as is performed on the training data for the
model. We will ensure that this constraint is built into the evaluation of our models by splitting
the training and test datasets prior to any data preparation. This means that any knowledge in
the data in the test set that could help us better prepare the data (e.g. the words used) are
unavailable in the preparation of data used for training the model.

That being said, we will use the last 100 positive reviews and the last 100 negative reviews
as a test set (100 reviews) and the remaining 1,800 reviews as the training dataset. This is a
90% train, 10% split of the data. The split can be imposed easily by using the lenames of the
reviews where reviews named 000 to 899 are for training data and reviews named 900 onwards
are for test.

# 16.3.2 Loading and Cleaning Reviews

The text data is already pretty clean; not much preparation is required. Without getting bogged
down too much in the details, we will prepare the data using the following way:
- Split tokens on white space.
- Remove all punctuation from words.
- Remove all words that are not purely comprised of alphabetical characters.
- Remove all words that are known stop words.
- Remove all words that have a length  1 character.

We can put all of these steps into a function called clean doc() that takes as an argument
the raw text loaded from a le and returns a list of cleaned tokens. We can also dene a function
load doc() that loads a document from le ready for use with the clean doc() function. An
example of cleaning the rst positive review is listed below.

Running the example prints a long list of clean tokens. There are many more cleaning steps
we may want to explore and I leave them as further exercises.

# 16.3.3 Clean All Reviews and Save

We can now use the function to clean reviews and apply it to all reviews. To do this, we will
develop a new function named process docs() below that will walk through all reviews in a
directory, clean them, and return them as a list. We will also add an argument to the function
to indicate whether the function is processing train or test reviews, that way the lenames can
be ltered (as described above) and only those train or test reviews requested will be cleaned
and returned. The full function is listed below.

We can call this function with negative training reviews. We also need labels for the train
and test documents. We know that we have 900 training documents and 100 test documents.
We can use a Python list comprehension to create the labels for the negative (0) and positive
(1) reviews for both train and test sets. The function below named load clean dataset() will
load and clean the movie review text and also create the labels for the reviews.

Finally, we want to save the prepared train and test sets to le so that we can load them
later for modeling and model evaluation. The function below-named save dataset() will save
a given prepared dataset (X and y elements) to a le using the pickle API (this is the standard
API for saving objects in Python).

# 16.3.4 Complete Example
We can tie all of these data preparation steps together. The complete example is listed below.

Running the example cleans the text movie review documents, creates labels, and saves the
prepared data for both train and test datasets in train.pkl and test.pkl respectively. Now
we are ready to develop our model.


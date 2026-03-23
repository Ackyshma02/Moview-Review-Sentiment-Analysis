import pandas as pd
import matplotlib.pyplot as plt
import re
import nltk
from nltk.corpus import stopwords
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import pickle as pk
from collections import Counter

nltk.download('stopwords')

data = pd.read_csv('IMDB Dataset.csv')

# Used to check number of values
print(data['sentiment'].value_counts())

# Remove null values
data.dropna(inplace=True)

print(data.head())

# text cleaning
stop_words = set(stopwords.words('english'))


def clean_review(review):
    print("Processing review...")
    review = re.sub(r'<.*?>', '', review)  # remove HTML tags
    cleaned = ' '.join(word for word in review.split() if word.lower() not in stop_words)
    return cleaned
print("Cleaning started...")
data['review'] = data['review'].apply(clean_review)
print("Cleaning finished!")


data['sentiment'] = data['sentiment'].replace(['positive', 'negative'], [1, 0])
data = data.infer_objects(copy=False)

print(data['sentiment'].value_counts())


# WORDCLOUD (NEGATIVE)
negative_reviews = data[data['sentiment'] == 0]['review']

print("Negative samples:", len(negative_reviews)) 

all_words = ' '.join(negative_reviews)

word_freq = Counter(all_words.split())

print("Negative word count:", len(word_freq))  

wordcloud = WordCloud(width=1000, height=400).generate_from_frequencies(word_freq)


plt.figure(figsize=(15, 12))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title("Negative Reviews WordCloud")
plt.show()

# WORDCLOUD (POSITIVE)
positive_reviews = data[data['sentiment'] == 1]['review']

print("Positive samples:", len(positive_reviews))  

all_words = ' '.join(positive_reviews)

word_freq = Counter(all_words.split())

print("Positive word count:", len(word_freq))  

wordcloud = WordCloud(width=1000, height=400).generate_from_frequencies(word_freq)

plt.figure(figsize=(15, 12))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title("Positive Reviews WordCloud")
plt.show()


# TF-IDF VECTORIZATION
cv = TfidfVectorizer(max_features=5000)

reviews = cv.fit_transform(data['review']).toarray()

# Convert labels to numeric
data['sentiment'] = data['sentiment'].replace(['positive', 'negative'], [1, 0])
data = data.infer_objects(copy=False)

print(data['sentiment'].value_counts())


model = LogisticRegression()

reviews_train, reviews_test, sent_train, sent_test = train_test_split(
    reviews, data['sentiment'], test_size=0.2, random_state=42
)

model.fit(reviews_train, sent_train)


predict = model.predict(reviews_test)

cm = confusion_matrix(sent_test, predict, labels=model.classes_)

display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
display.plot()

plt.title("Confusion Matrix")
plt.show()

pk.dump(model, open('model.pkl', 'wb'))
pk.dump(cv, open('scaler.pkl', 'wb'))

print("Model and vectorizer saved successfully!")
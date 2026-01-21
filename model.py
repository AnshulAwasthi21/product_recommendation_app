# Importing Libraries
import nltk
# supplying the punkt, stopwords .. packages via nltk_data to comply with heroku deployment
nltk.data.path.append('./nltk_data')
# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('wordnet')
# nltk.download('omw-1.4')

import pandas as pd
import re, string, pickle as pk
from sklearn.feature_extraction.text import TfidfTransformer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import LancasterStemmer, WordNetLemmatizer

# Load required resources (without re-downloading)
stopword_list = stopwords.words('english')

# Load pre-trained artifacts once
count_vector = pk.load(open('pickle_file/count_vector.pkl', 'rb'))
tfidf_transformer = pk.load(open('pickle_file/tfidf_transformer.pkl', 'rb'))
model = pk.load(open('pickle_file/model.pkl', 'rb'))
recommend_matrix = pk.load(open('pickle_file/user_final_rating.pkl', 'rb'))

# Read only required columns
product_df = pd.read_csv('sample30.csv', sep=",", usecols=['name', 'reviews_text'])

# Text Preprocessing Functions
def remove_special_characters(text, remove_digits=True):
    pattern = r'[^a-zA-z0-9\s]' if not remove_digits else r'[^a-zA-z\s]'
    return re.sub(pattern, '', text)

def to_lowercase(words):
    return [word.lower() for word in words]

def remove_punctuation_and_splchars(words):
    return [remove_special_characters(re.sub(r'[^\w\s]', '', word)) for word in words if word.strip() != '']

def remove_stopwords(words):
    return [word for word in words if word not in stopword_list]

def stem_words(words):
    stemmer = LancasterStemmer()
    return [stemmer.stem(word) for word in words]

def lemmatize_verbs(words):
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(word, pos='v') for word in words]

def normalize(words):
    words = to_lowercase(words)
    words = remove_punctuation_and_splchars(words)
    words = remove_stopwords(words)
    return words

def lemmatize(words):
    return lemmatize_verbs(words)

def normalize_and_lemmaize(input_text):
    input_text = remove_special_characters(input_text)
    words = nltk.word_tokenize(input_text)
    words = normalize(words)
    lemmas = lemmatize(words)
    return ' '.join(lemmas)

def model_predict(text):
    word_vector = count_vector.transform(text)
    tfidf_vector = tfidf_transformer.transform(word_vector)
    return model.predict(tfidf_vector)

# Product Recommendation Function (Optimized)
def recommend_products(user_name):
    # import time
    # start = time.time()

    product_list = pd.DataFrame(recommend_matrix.loc[user_name].sort_values(ascending=False)[:20])
    product_frame = product_df[product_df.name.isin(product_list.index.tolist())]
    output_df = product_frame[['name', 'reviews_text']].copy()

    # Reduce memory usage for addresing R14 heroku Memory usage issue
    output_df = output_df.sample(n=20, random_state=42)

    output_df['lemmatized_text'] = output_df['reviews_text'].map(lambda text: normalize_and_lemmaize(text))
    output_df['predicted_sentiment'] = model_predict(output_df['lemmatized_text'])

    # print(f"recommend_products() took: {round(time.time() - start, 2)} seconds")
    return output_df

def top5_products(df):
    total_product = df.groupby(['name']).agg('count')
    rec_df = df.groupby(['name', 'predicted_sentiment']).agg('count').reset_index()
    merge_df = pd.merge(rec_df, total_product['reviews_text'], on='name')
    merge_df['%percentage'] = (merge_df['reviews_text_x'] / merge_df['reviews_text_y']) * 100
    merge_df = merge_df.sort_values(ascending=False, by='%percentage')
    return pd.DataFrame(merge_df['name'][merge_df['predicted_sentiment'] == 1][:5])

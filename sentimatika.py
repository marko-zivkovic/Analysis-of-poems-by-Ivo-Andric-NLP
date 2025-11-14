import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import nltk
from googletrans import Translator
import asyncio
nltk.download('vader_lexicon')

df = pd.read_csv('tekstovi_sentiment.tsv', sep='\t')
translator = Translator()
sid = SentimentIntensityAnalyzer()

# Asinhrona funkcija za prevođenje
async def translate_text(tekst):
    translated = await translator.translate(tekst, src="hr", dest="en")
    return translated.text
# Sinhrono izvršavanje prevođenja
def translate_column(df, column):
    loop = asyncio.get_event_loop()
    df['review'] = [loop.run_until_complete(translate_text(t)) for t in df[column]]
    return df


#translated_text = translator.translate(text_hr, src="hr", dest="en").text
df = translate_column(df, 'tekst')
df['scores'] = df['review'].apply(lambda review: sid.polarity_scores(review))
df['compound']  = df['scores'].apply(lambda score_dict: score_dict['compound'])
df['comp_score'] = df['compound'].apply(lambda c: 'pos' if c >=0 else 'neg')
print(df['label'].unique())
print(len(df))
print(df.head())
print(df[['label', 'review', 'comp_score']].to_string())


print(accuracy_score(df['label'],df['comp_score']))
print(classification_report(df['label'],df['comp_score']))
print(confusion_matrix(df['label'],df['comp_score']))
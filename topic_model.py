import pandas as pd
from googletrans import Translator
import asyncio

df = pd.read_csv('tekstovi_lda.tsv', sep='\t')
translator = Translator()

# Asinhrona funkcija za prevođenje
async def translate_text(tekst):
    translated = await translator.translate(tekst, src="hr", dest="en")
    return translated.text
# Sinhrono izvršavanje prevođenja
def translate_column(df, column):
    loop = asyncio.get_event_loop()
    df['prevod'] = [loop.run_until_complete(translate_text(t)) for t in df[column]]
    return df

npr = translate_column(df, 'tekst')
print(npr.head())

from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(max_df=0.95, min_df=2, stop_words='english')
dtm = cv.fit_transform(npr['prevod'])

from sklearn.decomposition import LatentDirichletAllocation
LDA = LatentDirichletAllocation(n_components=3,random_state=42)

LDA.fit(dtm)

print('Grab the vocabulry of the words = ',len(cv.get_feature_names_out()))
print('Give 10th feature = ', cv.get_feature_names_out()[10])
print('Size of first topic = ', len(LDA.components_[0]))
single_topic = LDA.components_[0]
# Returns the indices that would sort this array.
single_topic.argsort()
# Top 10 words for this topic:
print(single_topic.argsort()[-10:])
top_word_indices = single_topic.argsort()[-10:]
top_words = [cv.get_feature_names_out()[index] for index in top_word_indices]
print("Top words for this topic:", ", ".join(top_words))
for index,topic in enumerate(LDA.components_):
    print(f'THE TOP 10 WORDS FOR TOPIC #{index}')
    print([cv.get_feature_names_out()[i] for i in topic.argsort()[-10:]])
    print('\n')

topic_results = LDA.transform(dtm)   
npr['Topic'] = topic_results.argmax(axis=1)
print(npr.head(10))
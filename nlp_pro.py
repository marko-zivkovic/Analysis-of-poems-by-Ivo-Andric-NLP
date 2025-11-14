import spacy
from nltk.stem.snowball import SnowballStemmer
#python -m spacy download en_core_web_sm
# Učitaj NLP model
nlp = spacy.load("en_core_web_sm")
#nlp2 = spacy.load("xx_ent_wiki_sm")
nlp2 = spacy.load("hr_core_news_sm")
#print(nlp.pipe_names)
# Učitaj tekstualni fajl i pretvori ga u string
file_path = "Ivo Andric - imagetotext.info\\tekst3.txt" 
with open(file_path, "r", encoding="utf-8") as file:
    tekst = file.read()

srpski_stop_reci = {
    "и", "а", "али", "да", "не", "је", "сам", "су", "смо", "ће", "би", "бих",
    "како", "који", "која", "које", "тај", "та", "то", "од", "до", "за", "у", "на",
    "са", "се", "јер", "што", "док", "или", "већ", "све", "му", "ми", "ти", "те","[","]","(",")",":]"
}
srpski_stop_reci_2 = {
    "i", "a", "ali", "da", "ne", "je", "sam", "su", "smo", "će", "bi", "bih",
    "kako", "koji", "koja", "koje", "taj", "ta", "to", "od", "do", "za", "u", "na",
    "sa", "se", "jer", "što", "dok", "ili", "već", "sve", "mu", "mi", "ti", "te","[","]","(",")",":]"
}

#//////////tokenizacija/////////////
doc = nlp2(tekst)
#doc_rs = nlp_stanza(tekst)
#//////////segmentacija/////////////
segmenti = []
dugacke_recenice = []
for sentence in doc.sents:
    #print(sentence)
    segmenti.append(sentence)

najduza_recenica = ''
duzina_recenice = 0
for seg in segmenti:
    doc1 = nlp(str(seg))
    if(len(doc1) > 20):
        dugacke_recenice.append(seg)

    if(len(doc1) > duzina_recenice):
        duzina_recenice = len(doc1)
        najduza_recenica = seg

print("@@@ Broj najduzih recenica = " + str(len(dugacke_recenice)))
print("@@@ Najduza recenica ima = "+ str(duzina_recenice) +" tokena")
print(najduza_recenica)

#/////////stop reci/////////////
filtrirani_tekst = [token.text for token in doc if token.text.lower() not in srpski_stop_reci_2]
#print("@@@ Text without stop words:", '\n' ," ".join(filtrirani_tekst)) 

#////////lematizacija///////////
#for token in doc:
    #print(token.text, '\t', token.lemma_)

#////////stemovanje///////////
#stemmer = SnowballStemmer("croatian")
#for token in doc:
#    print(token.text, '\t', stemmer.stem(token.text))

#////////POS tagging////////////
broj_glagola = 0
broj_imenica = 0
for token in doc:
    if(token.pos_ == 'NOUN'):
        broj_imenica = broj_imenica + 1
    elif(token.pos_ == 'VERB'):
        broj_glagola = broj_glagola + 1
    #print(f"{token.text:{10}} {token.pos_:{10}} {token.tag_:{10}}")

print("@@@ Broj imenica = " + str(broj_imenica), " Broj glagola = " + str(broj_glagola))

#////////Entiteti/////////////
nlp_ner = spacy.load('trained_models/output/model-best')
doc_ner = nlp_ner(tekst)
nlp_ner2 = spacy.load('trained_models/output2/model-best')
doc_ner2 = nlp_ner2(tekst)

for ent in doc.ents:
    print(ent.text, " ----- " ,ent.label_)

#///////////Fraze/////////////
from collections import Counter
from itertools import islice

tokens = [token.text.lower() for token in doc if token.is_alpha and not token.is_stop]
# Funkcija za pravljenje n-grama
def get_ngrams(tokens, n):
    return zip(*[tokens[i:] for i in range(n)])
# Nađi sve bigrame (2-grame) i trigrame (3-grame)
bigrams = get_ngrams(tokens, 2)
trigrams = get_ngrams(tokens, 3)
# Izbroj pojavljivanja
bigram_counts = Counter(bigrams)
trigram_counts = Counter(trigrams)
print("\n")
# Prikaz najčešćih fraza
print("Najčešći bigrami:")
for phrase, count in bigram_counts.most_common(10):
    print(f"{' '.join(phrase)}: {count}")

print("\nNajčešći trigrami:")
for phrase, count in trigram_counts.most_common(10):
    print(f"{' '.join(phrase)}: {count}")

#/////////Ekstrakcija ključnih reči////////////// 
# ne radi doc.noun_chunks za hrvatski jezik
print("\n")
for token in doc:
    if token.pos_ == "NOUN":  # Po imenicama izdvoji glavne reci
        print(f"Imenica: {token.text}, Head: {token.head.text}, Ostatak fraze: {[child.text for child in token.children]}")

from sklearn.feature_extraction.text import TfidfVectorizer

# Remove stop words
filtered_tokens = [token for token in doc if token.text.lower() not in srpski_stop_reci_2]
# Use part-of-speech tagging to identify the nouns in the filtered tokens
nouns = [token.text for token in filtered_tokens if token.pos_ == "NOUN"]
# Kreiranje stringa od imenica
processed_text = ' '.join(nouns)
# TF-IDF analiza
vectorizer = TfidfVectorizer()
tfidf = vectorizer.fit_transform([processed_text])
# Sortiranje reči po važnosti
top_nouns = sorted(vectorizer.vocabulary_, key=lambda x: tfidf[0, vectorizer.vocabulary_[x]], reverse=True)[:3]
print("Najvažnije imenice:", top_nouns)

#///////////WordCloud/////////////
from wordcloud import WordCloud
import matplotlib.pyplot as plt

wordcloud = WordCloud(width=800, height=400, background_color='white').generate(tekst)
# Showing WordCloud
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off') 
plt.show()

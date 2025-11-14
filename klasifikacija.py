#klasifikacija Rečenica Ive Andrića 
import pandas as pd
from tabulate import tabulate
from sklearn.model_selection import train_test_split

df = pd.read_csv('tekstovi_pisaca1.tsv', sep = '\t')
#print(tabulate(df.head(), headers="keys", tablefmt="grid"))
#print(df.columns)
print(df['Pisac'].unique())
print(len(df))

X = df['Tekst']
#print(X)
Y = df['Pisac']
#print(Y)

x_train, x_test, y_train, y_test = train_test_split(X,Y, test_size=0.33, random_state=42)
print(pd.Series(x_train).isna().sum())

#CountVectorizer radi tokenizaciju i stop-reci i pretvara dokumente u vektore
from sklearn.feature_extraction.text import CountVectorizer
count_vect = CountVectorizer()
X_train_counts = count_vect.fit_transform(x_train)
X_train_counts.shape

#Normalizacija izmedju duzih i kracih dokumenata deljenjem njihovih reci sa ukupnim brojem reci, 
#svaki dokument ce imati slucnu vrednost
from sklearn.feature_extraction.text import TfidfTransformer
tfidf_transformer = TfidfTransformer()
X_train_tfidf = tfidf_transformer.fit_transform(X_train_counts)
X_train_tfidf.shape

#Kombinacija CountVectorizer and TfidTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(x_train)
X_train_tfidf.shape

#Train a Classifier
from sklearn.svm import LinearSVC
clf = LinearSVC()
clf.fit(X_train_tfidf,y_train)

#Napravi Pipeline
from sklearn.pipeline import Pipeline
text_clf = Pipeline([('tfidf', TfidfVectorizer()),
                     ('clf', LinearSVC()),
])
#Feed the training data through the pipeline
text_clf.fit(x_train, y_train)
#Test the classifier and display results
predictions = text_clf.predict(x_test)
from sklearn import metrics
print(metrics.confusion_matrix(y_test,predictions))
print(metrics.classification_report(y_test,predictions))
print(metrics.accuracy_score(y_test,predictions))

#Ivo
rez1 = text_clf.predict(["Javite se za pismo je dockan, jer u nedelju putujem preko Stalaća, dakle do viđenja u Beogradu vaš Ivo Andrić."])
rez2 = text_clf.predict(["I ovde su dani sunčani, ali ne znam dokle Jašem i šetam dosta, čuvajte zdravlje."])
#Tin
rez3 = text_clf.predict(["Samo iz svog duplja skriti šaptač sluti koliko je pakla u vrelom sonetu, koliko je plača u pijanu smijehu."])
rez4 = text_clf.predict(["A dok lišće parka u jeseni žuti, snivam zgasli tamjan palu Suncokretu i glas bola nudim planinskomu ehu."])
print(rez4)
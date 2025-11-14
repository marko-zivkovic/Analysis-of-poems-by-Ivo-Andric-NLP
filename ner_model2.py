import spacy
import json
from spacy.tokens import DocBin
from tqdm import tqdm
from sklearn.model_selection import train_test_split

#///////////////////////////////////////////////////
# Load the annotated data from a JSON file
cv_data = json.load(open('custom_ner2.json','r'))
# Display the number of items in the dataset
print(len(cv_data))
# Display the first item in the dataset
print(cv_data[0])
nlp1 = spacy.load("hr_core_news_sm")
file_path = "Ivo Andric - imagetotext.info\\tekst3.txt" 
with open(file_path, "r", encoding="utf-8") as file:
    tekst = file.read()
doc1 = nlp1(tekst)
#////////////////Entiteti u tekstovima/////////////////
for enty in doc1.ents:
  print(enty.text, enty.label_)
# /////////////////////////////////////////////////////////////
def get_spacy_doc(file, data):
  # Create a blank spaCy pipeline
  nlp = spacy.blank('hr')
  db = DocBin()
  # Iterate through the data
  for text, annot in tqdm(data):
    doc = nlp.make_doc(text)
    annot = annot['entities']
    ents = []
    entity_indices = []
    # Extract entities from the annotations
    for start, end, label in annot:
      skip_entity = False
      for idx in range(start, end):
        if idx in entity_indices:
          skip_entity = True
          break
      if skip_entity:
        continue

      entity_indices = entity_indices + list(range(start, end))
      try:
        span = doc.char_span(start, end, label=label, alignment_mode='strict')
      except:
        continue

      if span is None:
        # Log errors for annotations that couldn't be processed
        err_data = str([start, end]) + "    " + str(text) + "\n"
        file.write(err_data)
      else:
        ents.append(span)
    try:
      doc.ents = ents
      db.add(doc)
    except:
      pass
  return db
#////////////////////////////////////////////////////////////////
#/////////////model
# Split the annotated data into training and testing sets
train, test = train_test_split(cv_data, test_size=0.2)
# Display the number of items in the training and testing sets
print(len(train))
print(len(test))
# Open a file to log errors during annotation processing
file = open('trained_models/train_file2.txt','w')
# Create spaCy DocBin objects for training and testing data
db = get_spacy_doc(file, train)
db.to_disk('trained_models/train_data2.spacy')
db = get_spacy_doc(file, test)
db.to_disk('trained_models/test_data2.spacy')
# Close the error log file
file.close()
# Training model
# python -m spacy train config.cfg  --output trained_models/output  --paths.train trained_models/train_data2.spacy  --paths.dev trained_models/test_data2.spacy
nlp = spacy.load('trained_models/output/model-best')
doc = nlp("Javljena nam je smrt našeg dragog lepog i zgodnog Milutina.")
for enty in doc.ents:
  print(enty.text, enty.label_)
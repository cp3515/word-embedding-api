#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Sep 28 17:12:59 2025

@author: chloepupaiboon
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 19:17:40 2025

@author: chloepupaiboon
Assignment 1: Adding word embeddings functionality to Module 3 API
"""

from typing import Union, List
from fastapi import FastAPI
from pydantic import BaseModel
import spacy
from app.bigram_model import BigramModel

app = FastAPI()

# Load spaCy model, small version to work better with docker
nlp = spacy.load("en_core_web_sm")

# Sample corpus for the bigram model
corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective"
]

bigram_model = BigramModel(corpus)

class TextGenerationRequest(BaseModel):
    start_word: str
    length: int

# Root endpoint
@app.get("/")
def read_root():
    return {"Hello": "World"}

# Original bigram endpoint 
@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(request.start_word, request.length)
    return {"generated_text": generated_text}

# calculate_embedding function
@app.get("/embedding/{word}")
def calculate_embedding(word: str):
    word_doc = nlp(word)
    return {"embedding": word_doc.vector.tolist()}

# calculate_similarity function  
@app.get("/similarity/{word1}/{word2}")
def calculate_similarity(word1: str, word2: str):
    return {"similarity": nlp(word1).similarity(nlp(word2))}
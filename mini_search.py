"""
Mini Search Engine - Phase 1 
Author: Alexandria Roberts
Course:MSCS 532 - Data Structures and Algorithms
Date: November 2025

This version implements the basic data structures needed for a small search engine:
- Tokenization
- Inverted index
- Term frequency (TF)
- Document frequency (DF)
- TF-IDF ranking
"""

import math 
from collections import defaultdict, Counter

class MiniSearchEngine:
    """Basic inverted-index search engine with TF-IDF ranking."""

    def __init__(self):
        self.docs = {}
        self.postings = defaultdict(list)
        self.tf = Counter()
        self.df = Counter()
        self.N = 0

    def _tokenize(self, text: str):
        """Normalize text and then split into lowercase tokens."""
        clean = ''.join(ch.lower() if ch.isalnum() else ' '  for ch in text)
        return [t for t in clean.split() if t]

    def add_doc(self, doc_id: int, text: str):
        self.docs[doc_id] = text
        self.N = len(self.docs)
        tokens = self._tokenize(text)
        counts = Counter(tokens)
        for term, c in counts.items():
            self.tf[(term, doc_id)]= c
            self.df[term] += 1
            self.postings[term].append(doc_id)

        for term in counts.keys():                       
            self.postings[term] = sorted(set(self.postings[term]))
    
    def _tfidf(self, term: str, doc_id: int) ->  float:
        """Compute TF-IDF weight for a term in a document."""
        tf = self.tf[(term, doc_id)]
        idf = math.log(1 + (self.N/ (1 + self.df[term])))
        return (1 + math.log(tf)) * idf

    def search(self, query: str, k: int = 5):
        """Return top-k documents ranked by TF-IDF score."""
        terms = self._tokenize(query)
        if not terms:
            return []

        candidates = set()
        for t in terms:
            candidates.update(self.postings.get(t, []))
        
        scores = []
        for doc_id in candidates:
            score = sum(self._tfidf(t, doc_id) for t in terms if (t, doc_id) in self.tf)
            scores.append((score, doc_id))
        scores.sort(reverse=True)
        return scores[:k]

#---------Demo (reuired for PD1)--------------#

if __name__== "__main__":
    engine = MiniSearchEngine()

    docs = {
         0: "Cats like pillows",
         1: "Dogs like couches",
         2: "Cats and dogs like treats",
         3: "Milk is good for cats",
         4: "Bones are good for dogs",
    }

    for i, t in docs.items():
        engine.add_doc(i, t)

    queries = ["cats", "dogs", "cats milk"]

    for q in queries:
        print(f"\nQuery: {q}")
        results = engine.search(q)
        for score, doc_id in results:
            print(f" doc {doc_id}: {engine.docs[doc_id]} (score={score:.3f})")


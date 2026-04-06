This project implements a bigram Hidden Markov Model (HMM) for Part-of-Speech tagging using the Penn Treebank WSJ dataset.
The system includes:
Training a fully observed HMM
Add-α smoothing for transition and emission probabilities
Viterbi decoding for sequence prediction
A baseline most-frequent-tag tagger
Evaluation on the development and test sets

Project Structure
A3--|
├── hmm.py  
 ├── viterbi_baseline.py  
 ├── starter_code.py  
 ├── data/  
 └── README.md

Run the project
python3 viterbi_baseline.py

Requirements
Python 3.8+
nltk
Penn Treebank WSJ dataset

Install dependencies
pip install nltk

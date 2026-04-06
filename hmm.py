"""
This file implement a bigram HMM with add-α smoothing. Remember to 
include ⟨START⟩ and ⟨STOP⟩ tokens at the beginning and ending of 
each sentence.
"""

import os
from collections import defaultdict, Counter
import nltk
import math
from starter_code import load_treebank_splits, get_token_tag_tuples


class HMMTrainer:
    """
    Trains a fully observed bigram HMM
    - Transition probabilities P(t_i | t_{i-1})
    - Emission probabilities P(w_i | t_i)
    Using add-alpha (MAP) smoothing
    """
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

        # P(cur_tag | prev_tag) = transition probs[prev_tag][cur_tag]
        self.transition_probs = defaultdict(dict)

        # P(word | tag) = emission_probs[tag][word]
        self.emission_probs = defaultdict(dict)

        self.transition_log_probs = defaultdict(dict)
        self.emission_log_probs = defaultdict(dict)

        self.tags = set()
        self.vocab = set()


    def train(self, tagged_sents):
        """
        Training bigram HMM
        tagged_sents: list of sentences, each sentence is a list of (word, tag) pairs
        """
        # Count tables
        transition_counts = defaultdict(lambda: defaultdict(int))
        emission_counts = defaultdict(lambda: defaultdict(int))
        tag_counts = defaultdict(int)

        # Add <START> and <STOP> and collect counts
        for sent in tagged_sents:
            # split sentence into word and tag sequence
            words = [w for (w, t) in sent]
            tags =[t for (w, t) in sent]

            words = ["<START>"] + words +["<STOP>"]
            tags = ["<START>"] + tags + ["<STOP>"]

            for t in tags:
                self.tags.add(t)

            for w in words:
                if w not in ("<START>", "<STOP>"):
                    self.vocab.add(w)

            # count transitions
            for i in range(1, len(tags)):
                prev_tag = tags[i - 1]
                cur_tag = tags[i]
                transition_counts[prev_tag][cur_tag] += 1

            # count emissions
            for i in range(1, len(tags)-1):
                tag = tags[i]
                word = words[i]
                emission_counts[tag][word] += 1
                tag_counts[tag] += 1

        all_tags = self.tags
        vocab_list = self.vocab
        num_tags = len(all_tags)
        vocab_size = len(vocab_list)
        self.tag_counts = dict(tag_counts)
        alpha = self.alpha

        # transition probabilities
        for prev_tag in all_tags:
            total_prev = sum(transition_counts[prev_tag].values())

            for cur_tag in all_tags:
                count = transition_counts[prev_tag].get(cur_tag, 0)

                prob = (count + alpha) / (total_prev + (alpha * num_tags))
                self.transition_probs[prev_tag][cur_tag] = prob
                self.transition_log_probs[prev_tag][cur_tag] = math.log(prob)

        # emission probabilities
        for tag in all_tags:
            if tag in ("<START>", "<STOP>"):
                continue
            total_tag = tag_counts[tag]

            for word in emission_counts[tag]:
                count = emission_counts[tag].get(word, 0)
                prob = (count + alpha) / (total_tag + (alpha * vocab_size))

                self.emission_probs[tag][word] = prob
                self.emission_log_probs[tag][word] = math.log(prob)
        
        print(f"Number of tags (including START/STOP): {len(all_tags)}")
        
    

def main():
    # Set path for datadir
    datadir = os.path.join("data", "penn-treeban3-wsj", "wsj")

    train, dev, test = load_treebank_splits(datadir)

    # convert to (word, tag) tuples
    train_sentence = [get_token_tag_tuples(sent) for sent in train]

    trainer = HMMTrainer(alpha=1.0)
    trainer.train(train_sentence)

    print("Sample transition P(NN|DT):", trainer.transition_probs["DT"]["NN"])
    print("Sample emission P('the'|DT):", trainer.emission_probs["DT"].get("the", None))


if __name__ == '__main__':
    main()   


"""
This file implement the Viterbi algorithm to find the best POS tag sequence, 
add-α smoothing, with α= 1, implement a baseline tagger, which assigns the most 
frequent tag for each word, as observed in the training set.
"""

import os
from collections import defaultdict, Counter
import nltk
import math
from sklearn import metrics
import numpy as np
from starter_code import (load_treebank_splits, 
                          get_token_tag_tuples,
                          evaluate)
from hmm import HMMTrainer


def viterbi(words, hmm_trainer):
    """
    Run Viterbi on a single sentence (list of tokens)
    """
    transition_log = hmm_trainer.transition_log_probs
    emission_log = hmm_trainer.emission_log_probs
    tags = hmm_trainer.tags
    vocab = hmm_trainer.vocab
    alpha = hmm_trainer.alpha
    tag_counts = hmm_trainer.tag_counts

    all_tags = [t for t in tags if t not in ("<START>", "<STOP>")]
    vocab_size = len(vocab)
    n = len(words)
    T = len(all_tags)

    def get_emission_log_prob(word, tag):
        if word in emission_log[tag]:
            return emission_log[tag][word]
        else:
            # Unseen word with this tag - apply smoothing formula
            total_tag = tag_counts.get(tag, 0)
            return math.log(alpha / (total_tag + alpha * vocab_size))


    # table
    viterbi = [[float("-inf")] * T for _ in range(n)]
    backpointer = [[None] * T for _ in range(n)]

    # initialization 
    w0 = words[0]
    for j, tag in enumerate(all_tags):
        transition = transition_log["<START>"].get(tag, float("-inf"))
        emission = get_emission_log_prob(w0, tag)
        viterbi[0][j] = transition + emission
        backpointer[0][j] = None

    # recursion
    for i in range(1, n):
        w = words[i]
        for j, cur_tag in enumerate(all_tags):
            emission = get_emission_log_prob(w, cur_tag)
            best_score = float("-inf")
            best_prev_idx = None

            for k, prev_tag in enumerate(all_tags):
                transition = transition_log[prev_tag].get(cur_tag, float("-inf"))
                score = viterbi[i - 1][k] + transition + emission

                if score > best_score:
                    best_score = score
                    best_prev_idx = k

            viterbi[i][j] = best_score
            backpointer[i][j] = best_prev_idx


    final_score = float("-inf")
    final_index = None

    for j, tag in enumerate(all_tags):
        transition_stop = transition_log[tag].get("<STOP>", float("-inf"))
        score = viterbi[n - 1][j] + transition_stop
        if score > final_score:
            final_score = score
            final_index = j

    # backtrace
    final_tags = [None] * n
    index = final_index
    for i in range(n - 1, -1, -1):
        final_tags[i] = all_tags[index]
        if i > 0:
            index = backpointer[i][index] 

    return final_tags


class BaselineTagger:
    """
    baseline tagger, which assigns the most frequent tag for each word, as observed in the
    training set.
    """
    def __init__(self, train_sentence):
        word_tag_counts = defaultdict(Counter)
        tag_counts = Counter()

        for sent in train_sentence:
            for w, t in sent:
                word_tag_counts[w][t] += 1
                tag_counts[t] += 1

        self.word_to_tag = {}
        for w, tag_counter in word_tag_counts.items():
            most_common_tag = tag_counter.most_common(1)[0][0]
            self.word_to_tag[w] = most_common_tag

        self.default_tag = tag_counts.most_common(1)[0][0]
        
    def tag_sentence(self, words):
        return [self.word_to_tag.get(w, self.default_tag) for w in words]


def flatten_tags(tagged_sentence):
    return [str(tag) for sent in tagged_sentence for (_, tag) in sent]


def decode_split(sentences, hmm_trainer):
    preds = []
    for sent in sentences:
        words = [w for (w, t) in sent]
        pred_tags = viterbi(words, hmm_trainer)
        preds.append(list(zip(words, pred_tags)))

    return preds


def accuracy_on_split(gold_sentence, pred_sentence):
    gold = flatten_tags(gold_sentence)
    pred = flatten_tags(pred_sentence)

    return metrics.accuracy_score(gold, pred)


def main():
    # Set path for datadir
    datadir = os.path.join("data", "penn-treeban3-wsj", "wsj")

    train, dev, test = load_treebank_splits(datadir)

    # convert to (word, tag) tuples
    train_sentence = [get_token_tag_tuples(sent) for sent in train]
    dev_sentence = [get_token_tag_tuples(sent) for sent in dev]
    test_sentence = [get_token_tag_tuples(sent) for sent in test]

    # Baseline
    baseline = BaselineTagger(train_sentence)

    print("\nRunning Baseline on DEV set...")
    alphas = [1.0, 0.5, 1.0, 2.0]
    best_alpha = None
    best_dev_acc = -1.0

    for a in alphas:
        print(f"\n--- alpha = {a} ---")
        hmm_tmp = HMMTrainer(alpha=a)
        hmm_tmp.train(train_sentence)

        dev_pred = decode_split(dev_sentence, hmm_tmp)
        dev_acc = accuracy_on_split(dev_sentence, dev_pred)

        print(f"DEV accuracy = {dev_acc:.4f}")

        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            best_alpha = a

    print(f"\nBest alpha = {best_alpha} (DEV acc = {best_dev_acc:.4f})")

    print("\nTraining final HMM with best alpha on TRAIN...")
    hmm_trainer = HMMTrainer(alpha=best_alpha)
    hmm_trainer.train(train_sentence)

    # 3. Evaluate on DEV
    print("\nRunning HMM (Viterbi) on DEV set...")
    hmm_dev_pred = decode_split(dev_sentence, hmm_trainer)

    print("=== HMM (Viterbi) on DEV ===")
    evaluate(dev_sentence, hmm_dev_pred)

    print("\nRunning Baseline on DEV set...")
    base_dev_pred = []
    for sent in dev_sentence:
        words = [w for (w, t) in sent]
        tags = baseline.tag_sentence(words)     
        base_dev_pred.append(list(zip(words, tags)))

    print("=== Baseline on DEV ===")
    evaluate(dev_sentence, base_dev_pred)  

    # evaluation on TEST 
    print("\nRunning HMM (Viterbi) on TEST set...")
    hmm_test_pred = decode_split(test_sentence, hmm_trainer)

    print("=== HMM (Viterbi) on TEST ===")
    evaluate(test_sentence, hmm_test_pred)  

    print("\nRunning Baseline on TEST set...")
    base_test_pred = []
    for sent in test_sentence:
        words = [w for (w, t) in sent]
        tags = baseline.tag_sentence(words)     
        base_test_pred.append(list(zip(words, tags)))

    print("=== Baseline on TEST ===")
    evaluate(test_sentence, base_test_pred) 

    # precision /recall /f1 + confusion matrix
    gold = flatten_tags(test_sentence)
    pred = flatten_tags(hmm_test_pred)

    print(metrics.classification_report(gold, pred, digits=4))

    labels = sorted(set(gold))
    cm = metrics.confusion_matrix(gold, pred, labels=labels)

    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)

    pairs = []
    for i, true_tag in enumerate(labels):
        for j, pred_tag in enumerate(labels):
            if cm_off[i, j] > 0:
                pairs.append((cm_off[i, j], true_tag, pred_tag))

    pairs.sort(reverse=True)

    print("\nTop tag confusions (true → predicted):")
    for count, t_true, t_pred in pairs[:10]:
        print(f"{t_true} → {t_pred}: {count}")



if __name__ == "__main__":
    main()
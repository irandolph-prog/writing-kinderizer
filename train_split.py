import csv
import math
import random
from collections import defaultdict
from pathlib import Path

TRAIN_FRACTION = 0.8
rng = random.Random(25)
tweets_by_class = defaultdict(list)

def split_tweets(path='data/raw/toxic-tweets.csv', rand=25, train_fraction=0.8):
    if (
        isinstance(train_fraction, bool)
        or not isinstance(train_fraction, (int, float))
        or not math.isfinite(train_fraction)
        or not 0 < train_fraction < 1
    ):
        raise ValueError('train_fraction must be a finite number between 0 and 1')

    rng = random.Random(rand)
    tweets_by_class = defaultdict(list)

    with Path(path).open(encoding='utf-8-sig', newline='') as csv_file:
        for row in csv.DictReader(csv_file):
            tweets_by_class[row['Toxicity']].append(row)

    train_tweets = []
    test_tweets = []
    for label, tweets in sorted(tweets_by_class.items()):
        rng.shuffle(tweets)
        train_count = int(len(tweets) * train_fraction)
        test_count = len(tweets) - train_count
        train_tweets.extend(tweets[:train_count])
        test_tweets.extend(tweets[train_count:])
        print(f'Class {label}: train {train_count}/{len(tweets)} '
            f'({train_count / len(tweets):.2%}), test {test_count}/{len(tweets)} '
            f'({test_count / len(tweets):.2%})')

    rng.shuffle(train_tweets)
    rng.shuffle(test_tweets)

    return train_tweets, test_tweets
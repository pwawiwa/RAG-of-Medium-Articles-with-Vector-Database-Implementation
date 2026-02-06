#!/usr/bin/env python3
"""EDA: generate wordcloud and n-gram frequency CSVs from cleaned parquet.

Usage: python3 scripts/eda_wordcloud.py --input data/processed/cleaned_all.parquet
"""
import os
import argparse
import pandas as pd
from pathlib import Path
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
import nltk
from nltk.corpus import stopwords


def ensure_nltk():
    try:
        _ = stopwords.words('english')
    except Exception:
        nltk.download('stopwords')


def top_ngrams(series, ngram_range=(1,1), top_k=50, stop_words=None):
    # CountVectorizer expects stop_words as list or 'english' or None
    if stop_words is not None and not isinstance(stop_words, (list, str)):
        stop_words = list(stop_words)
    vec = CountVectorizer(ngram_range=ngram_range, stop_words=stop_words, max_features=20000)
    X = vec.fit_transform(series.astype(str))
    sums = X.sum(axis=0)
    freqs = [(word, int(sums[0, idx])) for word, idx in vec.vocabulary_.items()]
    freqs = sorted(freqs, key=lambda x: x[1], reverse=True)
    return freqs[:top_k]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/processed/cleaned_all.parquet')
    parser.add_argument('--outdir', default='reports/figures')
    parser.add_argument('--topk', type=int, default=100)
    args = parser.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    # load data
    if Path(args.input).exists():
        df = pd.read_parquet(args.input)
    else:
        # fallback to sample
        sample = Path('data/processed/cleaned_sample_full.csv')
        sample2 = Path('data/processed/cleaned_sample_v2.csv')
        if sample.exists():
            df = pd.read_csv(sample)
        elif sample2.exists():
            df = pd.read_csv(sample2)
        else:
            raise SystemExit('No input file found')

    # choose text column
    text_col = 'text_clean' if 'text_clean' in df.columns else ('text' if 'text' in df.columns else None)
    if text_col is None:
        raise SystemExit('No text column found in input')

    ensure_nltk()
    stop_words = set(stopwords.words('english'))

    texts = df[text_col].dropna().astype(str)

    # compute top unigrams and bigrams
    unigrams = top_ngrams(texts, ngram_range=(1,1), top_k=args.topk, stop_words=stop_words)
    bigrams = top_ngrams(texts, ngram_range=(2,2), top_k=args.topk, stop_words=stop_words)

    pd.DataFrame(unigrams, columns=['token','count']).to_csv(os.path.join(args.outdir, 'top_unigrams.csv'), index=False)
    pd.DataFrame(bigrams, columns=['token','count']).to_csv(os.path.join(args.outdir, 'top_bigrams.csv'), index=False)

    # make wordcloud from unigram frequencies
    freq_dict = dict(unigrams)
    wc = WordCloud(width=1400, height=800, background_color='white').generate_from_frequencies(freq_dict)
    wc_path = os.path.join(args.outdir, 'wordcloud.png')
    wc.to_file(wc_path)

    # bar plot of top 30 unigrams
    top30 = unigrams[:30]
    tokens = [t for t,c in top30]
    counts = [c for t,c in top30]
    plt.figure(figsize=(12,6))
    plt.bar(tokens, counts)
    plt.xticks(rotation=70)
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, 'top_unigrams_bar.png'))
    print('Wrote outputs to', args.outdir)


if __name__ == '__main__':
    main()

# Paragraph Embedding (Doc2Vec) on 20 Newsgroups

Trains a Doc2Vec (DBOW) model on four categories of 20 Newsgroups and finds nearest neighboring documents by Euclidean distance in embedding space.

## Categories
- `rec.autos`
- `rec.motorcycles`
- `rec.sport.baseball`
- `rec.sport.hockey`

## Method
- Tokenization and preprocessing (stop/numeric/punctuation cleanup)
- Doc2Vec with `vector_size=100`, `window=5`, `min_count=2`, 20 epochs
- Euclidean distance nearest neighbors for target documents (`101551`, `103118`, `98657`, `52550`)
- 2D PCA visualization of document vectors

## Run

```bash
pip install -r requirements.txt
python doc2vec_analysis.py

Dataset Note
Uses the 20 Newsgroups dataset (20news-19997.tar.gz from qwone.com/~jason/20Newsgroups/). The archive (~16.5 MB) is downloaded and extracted at runtime into data/ and is not stored in the repository.
"""Doc2Vec paragraph embeddings and nearest-document search on 20 Newsgroups."""

import os
import re
import tarfile
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances

NEWSGROUPS = [
    "rec.autos",
    "rec.motorcycles",
    "rec.sport.baseball",
    "rec.sport.hockey",
]
TARGET_DOC_IDS = [101551, 103118, 98657, 52550]
DATA_DIR = "data"
ARCHIVE_URL = "http://qwone.com/~jason/20Newsgroups/20news-19997.tar.gz"


def ensure_dataset():
    """Download and extract 20news-19997.tar.gz if not already present."""
    os.makedirs(DATA_DIR, exist_ok=True)
    extracted_root = os.path.join(DATA_DIR, "20_newsgroups")
    if os.path.exists(extracted_root):
        return extracted_root

    archive_path = os.path.join(DATA_DIR, "20news-19997.tar.gz")
    if not os.path.exists(archive_path):
        print("Downloading 20 Newsgroups archive...")
        urllib.request.urlretrieve(ARCHIVE_URL, archive_path)

    print("Extracting archive...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(DATA_DIR)

    for root, dirs, _ in os.walk(DATA_DIR):
        if "rec.autos" in dirs:
            return root
    raise FileNotFoundError("Could not locate 20_newsgroups directory.")


def preprocess_text(text):
    if not isinstance(text, str):
        return []
    text = text.lower()
    text = re.sub(r"\S*@\S*\s?", " ", text)
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if len(t) > 2]


def load_documents(base_path):
    rows = []
    for group in NEWSGROUPS:
        group_path = os.path.join(base_path, group)
        if not os.path.exists(group_path):
            continue
        for fname in os.listdir(group_path):
            fpath = os.path.join(group_path, fname)
            if os.path.isdir(fpath) or fname.startswith("."):
                continue
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                digits = "".join(filter(str.isdigit, fname))
                doc_id = int(digits) if digits else len(rows) + 100000
                rows.append(
                    {"doc_id": doc_id, "content": content, "newsgroup": group, "filename": fname}
                )
            except Exception:
                continue
    return pd.DataFrame(rows)


def find_closest_documents(query_id, vectors_array, index_to_doc, df, k=5):
    doc_to_index = {d: i for i, d in enumerate(index_to_doc.values())}
    if query_id not in doc_to_index:
        return []
    q_idx = doc_to_index[query_id]
    dists = euclidean_distances(vectors_array[q_idx].reshape(1, -1), vectors_array)[0]
    order = np.argsort(dists)

    query_group = df.loc[df["doc_id"] == query_id, "newsgroup"].iloc[0]
    results = []
    for idx in order:
        did = index_to_doc[idx]
        if did == query_id:
            continue
        row = df.loc[df["doc_id"] == did].iloc[0]
        results.append(
            {
                "doc_id": did,
                "distance": float(dists[idx]),
                "newsgroup": row["newsgroup"],
                "same_group": row["newsgroup"] == query_group,
                "preview": " ".join(row["content"].split()[:25]),
            }
        )
        if len(results) >= k:
            break
    return results


if __name__ == "__main__":
    base_path = ensure_dataset()
    df = load_documents(base_path)
    print(f"Loaded {len(df)} documents")

    df["tokens"] = df["content"].apply(preprocess_text)
    df = df[df["tokens"].apply(len) >= 10].reset_index(drop=True)
    print(f"After filtering (<10 tokens removed): {len(df)} documents")

    tagged_docs = [
        TaggedDocument(words=row["tokens"], tags=[f"doc{row['doc_id']}"])
        for _, row in df.iterrows()
    ]

    model = Doc2Vec(
        vector_size=100,
        window=5,
        min_count=2,
        workers=4,
        dm=0,
        dbow_words=1,
        epochs=20,
        alpha=0.025,
        min_alpha=0.0001,
        seed=42,
    )
    model.build_vocab(tagged_docs)
    model.train(tagged_docs, total_examples=model.corpus_count, epochs=model.epochs)
    print(f"Vocab size: {len(model.wv)}")

    doc_vectors = {}
    for did in df["doc_id"].values:
        tag = f"doc{did}"
        if tag in model.dv:
            doc_vectors[did] = model.dv[tag]

    doc_ids_list = list(doc_vectors.keys())
    index_to_doc = {i: d for i, d in enumerate(doc_ids_list)}
    vectors_array = np.array([doc_vectors[d] for d in doc_ids_list])

    for qid in TARGET_DOC_IDS:
        if qid not in doc_vectors:
            print(f"\nTarget doc {qid} not found.")
            continue
        q_info = df.loc[df["doc_id"] == qid].iloc[0]
        print(f"\nQUERY Doc {qid} ({q_info['newsgroup']})")
        for rank, item in enumerate(
            find_closest_documents(qid, vectors_array, index_to_doc, df, k=5), 1
        ):
            status = "SAME" if item["same_group"] else "DIFF"
            print(
                f"  {rank}. Doc {item['doc_id']} | {item['newsgroup']} ({status}) "
                f"| dist={item['distance']:.4f} | {item['preview']}..."
            )

    # PCA visualization
    pca = PCA(n_components=2, random_state=42)
    v2d = pca.fit_transform(vectors_array)
    labels = [df.loc[df["doc_id"] == d, "newsgroup"].iloc[0] for d in doc_ids_list]

    colors = {
        "rec.autos": "#FF6B6B",
        "rec.motorcycles": "#4ECDC4",
        "rec.sport.baseball": "#45B7D1",
        "rec.sport.hockey": "#96CEB4",
    }
    plt.figure(figsize=(12, 8))
    for grp, col in colors.items():
        mask = [l == grp for l in labels]
        pts = v2d[np.array(mask)]
        if len(pts):
            plt.scatter(pts[:, 0], pts[:, 1], c=col, label=grp, alpha=0.5, s=20)

    plt.title("Doc2Vec Document Embeddings (PCA 2D)")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("document_clusters.png", dpi=150)
    plt.close()
    print("\nSaved document_clusters.png")
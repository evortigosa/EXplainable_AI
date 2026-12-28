"""
Rebuild the data sets of the T-Explainer paper in ``data/``.

Usage: python benchmarks/paper_data.py

- 20ft, 16ft: exactly the samples of the paper, a random batch of the synthetic data of OpenXAI
  (https://github.com/AI4LIFE-GROUP/OpenXAI, MIT license, Copyright (c) 2022 AI4LIFE-GROUP).
- banknote: https://doi.org/10.24432/C55P57 (CC BY 4.0).
- german: https://doi.org/10.24432/C5NC77 (CC BY 4.0), nine attributes; missing values are replaced by the mode.
- higgs: https://www.openml.org/d/23512, from https://doi.org/10.24432/C5V312 (CC BY 4.0).

The last column is the target. For its experiments the paper normalized banknote, german and higgs to [0, 1] with
the minimum and maximum of all rows, and split all data with ``train_test_split(train_size=0.8, random_state=1234)``.

Not included: the 4-FT sample was drawn without a seed and cannot be rebuilt (``xai_evaluation.datasets.make_4ft`` draws
new ones), and HELOC is available from FICO on request.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from xai_evaluation.datasets import make_clusters

UCI = "https://archive.ics.uci.edu/static/public"
SOURCES = {
    "banknote": (
        f"{UCI}/267/banknote+authentication.zip",
        "1e2acd9a2085fadf3d8145c12d3d22af853320d52294a6590c2eaf75fdc05227",
    ),
    "german": (
        f"{UCI}/144/statlog+german+credit+data.zip",
        "e12d9d5def6845c0622634a1cd2ab87fa470668c4298f1ec52a4e403376a435b",
    ),
    "higgs": (
        "https://openml.org/data/v1/download/2063675/higgs.arff",
        "66f2054c7182d72471a5f6e10fd5e3acc0582a5043516905905ff55d2d705151",
    ),
}


def download(name: str) -> io.BytesIO:
    url, expected = SOURCES[name]
    with urllib.request.urlopen(url, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"{url} has changed")
    return io.BytesIO(content)


def openxai(n_features: int, shuffle_seed: int) -> pd.DataFrame:
    """The batch of 1000 training rows that a PyTorch data loader drew for the paper."""
    random = np.random.RandomState(564)
    X, y, _ = make_clusters(2000, n_features=n_features, random_state=random)
    test = random.choice(len(X), len(X) // 5, replace=False)
    X, y = X.drop(index=test), y.drop(index=test)
    # torch.randperm(len(X), generator=torch.Generator().manual_seed(shuffle_seed))
    draws = np.frombuffer(np.random.RandomState(shuffle_seed).bytes(4 * (len(X) - 1)), dtype="<u4")
    order = np.arange(len(X))
    for i, draw in enumerate(draws):
        j = i + int(draw) % (len(X) - i)
        order[i], order[j] = order[j], order[i]
    normalized = pd.DataFrame(MinMaxScaler().fit_transform(X), columns=X.columns)
    return normalized.assign(target=y.to_numpy()).iloc[order[:1000]]


def banknote() -> pd.DataFrame:
    file = zipfile.ZipFile(download("banknote")).open("data_banknote_authentication.txt")
    return pd.read_csv(file, header=None, names=["variance", "skewness", "curtosis", "image_entropy", "target"])


def german() -> pd.DataFrame:
    """Credit risk (1 is good) with one-hot encoded categories."""
    raw = pd.read_csv(zipfile.ZipFile(download("german")).open("german.data"), sep=" ", header=None)
    housing = {"A151": "rent", "A152": "own", "A153": "free"}
    savings = {"A61": "little", "A62": "moderate", "A63": "quite rich", "A64": "rich"}
    checking = {"A11": "little", "A12": "moderate", "A13": "rich"}
    purpose = {"A40": "car", "A41": "car", "A42": "furniture/equipment", "A43": "radio/TV"}
    purpose |= {"A44": "domestic appliances", "A45": "repairs", "A46": "education", "A48": "education"}
    purpose |= {"A49": "business", "A410": "vacation/others"}
    numeric = {"Age": raw[12], "Job": raw[16].str[-1].astype(int) - 1, "Credit amount": raw[4], "Duration": raw[1]}
    categories = {
        "Sex": raw[8].isin(["A92", "A95"]).map({True: "female", False: "male"}),
        "Housing": raw[14].map(housing),
        "Saving accounts": raw[5].map(savings),
        "Checking account": raw[0].map(checking),
        "Purpose": raw[3].map(purpose),
    }
    filled = pd.DataFrame(categories).apply(lambda column: column.fillna(column.mode()[0]))
    encoded = pd.concat([pd.DataFrame(numeric), pd.get_dummies(filled, dtype=int)], axis=1)
    return encoded.assign(target=(raw[20] == 1).astype(int))


def higgs() -> pd.DataFrame:
    header, rows = download("higgs").read().decode().split("@data\n", 1)
    names = [line.split()[1] for line in header.splitlines() if line.startswith("@attribute")]
    data = pd.read_csv(io.StringIO(rows), header=None, names=names, na_values="?")
    X = data.drop(columns="class")
    return X.fillna(X.mean()).assign(target=data["class"].astype(int))


if __name__ == "__main__":
    folder = Path(__file__).parents[1] / "data"
    folder.mkdir(exist_ok=True)
    builders = {
        "20ft": lambda: openxai(20, 1732632097),
        "16ft": lambda: openxai(16, 1724422902),
        "banknote": banknote,
        "german": german,
        "higgs": higgs,
    }
    for name, build in builders.items():
        data = build()
        data.to_csv(folder / f"{name}.csv", index=False)
        print(f"{name}: {len(data)} rows, {data.shape[1] - 1} features")

# T-Explainer

Explain the predictions of any tabular model, and measure how good the explanations are.

- **`texplainer`** attributes a prediction to the features. It needs nothing but predictions, so it works with any
  regressor, any classifier that returns probabilities or scores, and any function that returns numbers. Nothing is
  drawn at random: the same model, data and instance always give the same explanation. In [our
  benchmark](#how-it-compares), it explained neural networks nearly as well as SHAP with its default settings, 100
  predictions about 30 times as fast, and 1,000 about 140 times.
- **`xai_evaluation`** measures how good explanations are, whatever method they come from: do they find the features
  that matter, are signs and sizes right, are they stable? It compares T-Explainer, SHAP, LIME, gradient-based methods
  or a method of your own, and does not depend on T-Explainer.

**When to use T-Explainer:** for neural networks, pipelines and other models that TreeSHAP does not support, above all
if you explain many predictions, or need the same result every time.

T-Explainer was introduced in [T-Explainer: A Model-Agnostic Explainability Framework Based on
Gradients](https://doi.org/10.1109/MIS.2025.3564330) (IEEE Intelligent Systems, 2025,
[preprint](https://arxiv.org/abs/2404.16495)). The package develops the idea of the article further: by default, an
attribution tells how much the value of a feature moves the prediction away from the average one, as SHAP values do. 
The slopes φᵢ of the article are available with `attribution="gradient"`, and 
[From the article to the package](#from-the-article-to-the-package) shows where everything is.

## Installation

Python 3.10 or later:

```bash
pip install "t-explainer[plots] @ git+https://github.com/evortigosa/EXplainable_AI"
```

This installs both packages. The extra `plots` installs the plots of SHAP. `baselines` installs SHAP and LIME, to
compare with. `captum` installs gradient-based methods and PyTorch. Without git, write
`https://github.com/evortigosa/EXplainable_AI/archive/refs/heads/main.zip` instead of the address after the `@`.

## Quick start

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from texplainer import TExplainer, plots

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
model = make_pipeline(StandardScaler(), MLPClassifier(max_iter=500, random_state=0)).fit(X_train, y_train)

explainer = TExplainer(model, X_train)
explanation = explainer(X_test, target=1)  # effects on the log-odds of class 1

explanation.ranking(0).head(3)  # the most important features of the first prediction
# worst concavity           -1.92
# worst fractal dimension   -1.82
# worst concave points      -1.69

explanation.to_frame()  # all attributions as a data frame
explanation.to_frame().abs().mean()  # the importance of each feature for all these predictions
plots.waterfall(explanation, 0, max_display=7)  # in a script, call matplotlib.pyplot.show() afterward
plots.beeswarm(explanation)
explanation.to_shap()  # for the other plots of SHAP
```

![The effects of single features lead from the average prediction to this one](examples/waterfall.png)

For the model, the concavity of this tumor divides the odds of class 1, benign, by 7 (e^1.92), compared with the
tumors in the training data. All effects together lead from the average prediction, `E[f(X)]`, to this one, `f(x)`.
They tell how the model works, not what causes the outcome. The notebook [quickstart.ipynb](examples/quickstart.ipynb)
explains the results step by step.

- **Unit:** the effects on a classifier are normally in log-odds: +1 multiplies the odds by 2.7, and -1 divides them by
  2.7. The probabilities are then `scipy.special.expit(explanation.predictions)`. A single effect does not have one: +1
  raises 50 to 73 %, and 99 to 99.6 %. For random forests, or with `log_odds=False`, effects are in probabilities, see
  [Options](#options).
- **Classes:** without `target`, every instance is explained for its most probable class, see `explanation.targets`.
  Name a class to compare instances, as in the beeswarm plot.
- **Why A and not B?** Take B as the only row of the background data:
  `TExplainer(model, X_test.iloc[[1]])(X_test.iloc[[0]])`. A feature with the same value in both then gets 0, unlike in
  the difference of two explanations.
- **Saving:** `joblib.dump(explainer, "explainer.joblib")` saves an explainer with its model. `joblib.load` needs the
  same versions of the packages. The file contains more than 100 rows of the background data, all values of columns with
  text or dates, such as names, and new text of the rows that it has explained, so do not share it if they are
  confidential. If the model is a function, define it in a module: a `lambda` cannot be saved.
- **Functions:** the model can also be a function that maps a batch of rows to outputs, such as
  `model.decision_function` or a call to a remote service. If it returns probabilities, add `log_odds=True`. The
  function gets a data frame of pandas if the background data are a data frame, also one of Polars, and an array of
  floats otherwise. The columns of a data frame keep their types, but floats always have 64 bits, and whole numbers
  become floats if their values hardly repeat, such as incomes, because their windows can end between two of them. The
  row labels are new: if the function needs them, make them a column, for example with `reset_index()`. The function
  does not know the names of the classes: `target` is the position of an output, such as
  `list(model.classes_).index("yes")`. If the outputs are different quantities, always name one.
- **Tables:** pass a data frame as you would pass it to the model, with text, categories, booleans, dates and missing
  values. The model can be a pipeline that encodes and fills them in, or one that takes them itself, as many tree
  ensembles do. New categories are explained too, if the model accepts them. Explanations and plots show text,
  categories and dates as they are, and booleans as 1 and 0.
- **Dates, counts, PyTorch, or features that are encoded already:** see [Special models and
  data](#special-models-and-data).

## How it works

An attribution tells what the value of a feature contributes to a prediction, compared with the values in the background
data. T-Explainer looks at this from two points of view:

1. **If the other rows got the value of the instance**, how much would their predictions gain on average? This average
   effect, known from [partial dependence plots](https://doi.org/10.1214/aos/1013203451), is measured once, when the
   explainer is created: with 100 rows of the background data and typical values of every feature.
2. **If the instance got the values of the other rows**, how much would its prediction lose on average? For this, the
   instance gets other values of the feature: both ends of a **window** around its own value, and four typical values of
   the data. These predictions are points of its curve in a plot of [individual conditional
   expectation](https://doi.org/10.1080/10618600.2014.907095) (ICE). They tell how its reaction to the feature differs
   from that of the other rows, because of its other features. In between, this difference is assumed to change
   linearly.

The mean of both effects counts. What these means miss of the difference between the prediction and the average
prediction is the **remainder**: the joint effects of three or more features, and errors of both effects, which are
measured at a few values. It is divided in proportion to the difference between the two effects of each feature, so that
the attributions add up to the prediction. Both effects are equal if a feature does not interact with others. It then
keeps its effect, whatever the others do.

- **The cost:** an explanation takes up to six predictions per feature, made in large batches. Creating the explainer
  takes one prediction for every row of the background data. Then each of 100 rows gets every typical value of every
  feature: this takes 2,000 predictions for a feature with many different values. Those whose values repeat can take
  more, but together at most 100,000, or 5,000 per feature if there are more than 20. Values beyond the background data
  and new categories take 100 predictions each when they are explained. Every call also predicts five rows of the
  background data again, and warns if a prediction has changed noticeably: the explainer belongs to the model as it was
  when the explainer was created. If creating it will probably take long, a warning estimates the time. If the model is
  slow, set `background_rows=20` and `typical_values=10`, and pass a sample of about 1,000 rows if there are more. This
  is less accurate: for the neural networks of our benchmark, the attributions then differed from SHAP values by 15
  instead of 12 %.
- **The window** reaches `step` (0.3) times the spread of the feature to both sides, and always to the median of the
  background data. The spread is the range of the feature if its values are evenly distributed, and less if there are
  long tails. The model only sees plausible values: windows end at the limits of the background data, and dates and
  features whose values repeat move between values that occur in it.
- **Values that repeat**, like counts, are all measured, up to 1,000 in total or 50 per feature. Otherwise, average
  effects are measured at about 20 values.
- **Categories** are compared with each other. Each of them takes 100 predictions when the explainer is created, and one
  more for every explanation. If a column with text has more than 1,000 that hardly repeat, such as names, those of 100
  rows stand for all others, which then count as new. Text and columns with a category type count as categories. So do
  whole numbers above 2^53, which are mostly identifiers and which floats would round, unless all of them are multiples
  of 1,000, like times in nanoseconds. Convert them to floats if they are quantities. If categories are one-hot encoded
  or have a number in a single column, declare them with `categorical_features`. What their numbers are does not matter
  then.
- **A missing value** counts as a value of its own. If some rows of the background data have none, the instance is also
  tried without it, which takes one more prediction.
- **Outliers** in the background data hardly change the size of the windows. Neither does a code such as -999 for
  missing values, if at most 5 % of the rows have it, or 1 % if most rows have the same value, as in a count that is
  mostly 0. With more of them, the slopes of `attribution="taylor"` and `"gradient"` can be far off, unless you set
  `feature_range`. The default attributions stay close to SHAP values. They depend on the share of such rows, because
  instances are compared with them like with all others.
- **The output** of a model with `predict_proba` is explained in log-odds. Where the model is certain, the probability
  hardly reacts to any single feature, so its changes explain little. [In our benchmark](benchmarks/log_odds.py) of 56
  neural networks and boosted trees, the remainder was smaller with log-odds for 54 of them. Models that count votes,
  such as random forests, single trees and k-nearest neighbors, are explained in probabilities, because a probability
  of exactly 0 has no finite log-odds. So are other models that return one for the background data.
  `explanation.output` tells which.
- **SHAP values** are what the attributions approximate, namely the interventional ones: a feature gets other values in
  the model while the others stay as they are, even if they depend on it. A feature that the model ignores gets 0. If
  features interact only in pairs, SHAP values are the mean of the two effects above, which follows from their
  [functional decomposition](https://arxiv.org/abs/2208.06151). Attributions and SHAP values are equal if the explained
  output is linear, as in linear regression and in logistic regression with two classes, and close if features do not
  interact. The stronger the interactions, the more they can differ.
- **The remainder** is in `explanation.remainder`. In [our benchmark](#how-it-compares), it was typically 11 to 22 % of
  the distance between a prediction and the average. T-Explainer warns if the remainders of all predictions in a call,
  taken together, are more than a quarter as large as the attributions. A small remainder says that the sum was right
  before it was divided, and not that every attribution is exact.

## Options

| Option | Use it to |
|---|---|
| `attribution="taylor"` | Use only a first-order Taylor expansion around the instance, which gave T-Explainer its name, instead of the default `"symmetric"`. The attributions are then slope times deviation from the average, the terms of the additive model in the article. The explainer is ready sooner, because it does not measure average effects. In [our benchmark](benchmarks/step_size.py) of 144 models, the default attributions always matched the effects of the features better, were more stable in 73 %, and only they add up. With `"taylor"`, a step of 0.5 is usually better in each of these respects. |
| `attribution="gradient"` | Report how sensitive the prediction is to each feature, even if its value is average: the slope at the instance times the range of the feature. |
| `step=0.1` | Get more accurate slopes with `attribution="gradient"`. Much smaller steps are noisy for tree ensembles, whose predictions change in jumps. Steps above 0.35 miss effects that change direction, such as a risk that is high at both ends of a range. The quality of the default attributions hardly depends on the step. |
| `further_values=16` | Get slightly more accurate attributions if features interact: every instance is tried with more than four typical values of each feature, which takes up to three times as many predictions. With 0, only the ends of the window are used, which takes a third of the predictions. In [our benchmark](benchmarks/exact_shap.py), the attributions then differed from SHAP values by 15 % for neural networks and 14 % for tree ensembles. |
| `background_rows=1000` | Measure average effects with more than 100 rows. The 100 rows are not drawn at random, but chosen so that they represent the predictions, whatever the order of the rows, columns and classes. The names of the columns only matter if many rows tie, as in perfectly balanced designs. In our tests, their attributions differed from those with all rows by 3 to 4 % in the median, by about 5 % or less for three quarters of the models, and by up to 18 %. Fewer rows save time if the model is slow or if there are thousands of features. |
| `typical_values=10` | Create the explainer sooner if there are many features or if the model is slow: average effects are measured at about 10 values of every feature, except categories, instead of about 20 or all that repeat. The attributions for neural networks are nearly as accurate then, but those for tree ensembles, whose predictions change in steps, are less accurate. |
| `log_odds=False` | Explain probabilities. They are easier to read, and features that change the probability most rank first a little more often. But signs and sizes are less accurate where the model is certain. For random forests, probabilities are nearly always the better choice, and the default. |
| `log_odds=True` | Explain log-odds if the model is a function that returns probabilities. |
| `categorical_features=[["color_red", "color_blue"], ["store"]]` | Declare the columns of categorical features that consist of numbers: one-hot encoded ones together, and single ones with a number for each category. The attributions then compare actual categories. The effect of a one-hot encoded feature is the sum over its columns: `explanation.merge({"color": ["color_red", "color_blue"]})` adds them up for rankings and plots. It does the same for numeric features that belong together, such as latitude and longitude. |
| `feature_range=(0, 1)` | Set the limits of the features instead of taking them from the data. Values of the background data beyond the limits are moved to them. Categories and dates have no limits. |

## Special models and data

- **Features that are encoded already:** to explain the columns that an encoder returns, pass the later steps of the
  pipeline, `TExplainer(pipeline[1:], pipeline[:1].transform(X_train))`, transform the instances in the same way, and
  declare the columns of each category with [`categorical_features`](#options). To keep their names, call
  `pipeline.set_output(transform="pandas")` before you fit it, with `OneHotEncoder(sparse_output=False)`.
- **Dates** count as quantities if their column has a date type of pandas. `datetime.date` objects and dates of pyarrow
  count as categories, which takes more predictions: convert them with `pd.to_datetime` if the model accepts that. If a
  model only uses the day of the week, for example, and most dates occur once, their attributions are less accurate.
  Explain the steps after the one that takes the dates apart instead.
- **Counts, prices and other positive numbers:** a regression model with a Poisson, gamma or Tweedie loss multiplies
  effects. Explain the logarithm of its predictions to see them as factors,
  `TExplainer(lambda X: np.log(model.predict(X)), X_train)`.
- **PyTorch:** pass a function that returns an array. For a classifier with several outputs, these are the probabilities
  of the classes. A single logit is a log-odds already and needs neither `softmax` nor `log_odds`.

```python
module.eval()  # no random dropout, no updates of batch normalization


def network(rows):
    with torch.no_grad():
        return module(torch.tensor(np.asarray(rows, dtype="float32"))).softmax(dim=1).numpy()


TExplainer(network, X_train, log_odds=True)
```

## Evaluating explanations

`xai_evaluation.metrics` compares any explainers on the same instances and perturbations. SHAP and LIME need the extra
`baselines`:

```python
from xai_evaluation import metrics
from xai_evaluation.baselines import lime_explainer, shap_explainer

explainers = {
    "T-Explainer": explainer,
    "SHAP": shap_explainer(model, X_train),
    "LIME": lime_explainer(model, X_train, num_samples=500),
}
some = X_test.iloc[:10]  # to save time; a reliable comparison needs at least 100 instances

metrics.prediction_gap(model, explainers, some, X_train)
metrics.faithfulness_correlation(model, explainers, some, X_train)
metrics.local_accuracy(model, explainers, some)
metrics.stability(model, explainers, some, X_train, n_samples=2)
metrics.consistency(model, explainers, some)
```

| Function | Question | Measures |
|---|---|---|
| `prediction_gap` | Do the features that rank first matter most? | `pgi` (high), `pgu` (low): change of the prediction when the most important features, or all others, get the values of other instances |
| `faithfulness_correlation` | Are signs and relative sizes right? | `correlation` (1) between attributions and the effects of replacing groups of features |
| `local_accuracy` | Do attributions add up to the prediction? | `error` (0) relative to the spread of the predictions, `lap` (1): share of instances where it is small |
| `stability` | Do similar instances get similar explanations? | `sensitivity` (0): change of the explanation if 1 % noise is added; `ris`, `ros`: the same, divided by the change of the input or the output; `res` (0): change between two runs without noise |
| `consistency` | Do neighbors in the data get more similar explanations? | `cai`, `excess` (high) |
| `agreement` | How far are the attributions from those of another explainer, the last argument, e.g. `explainers["SHAP"]`? | `distance` (0) relative to their size, as in the third table [below](#how-it-compares) |

No metric is enough on its own: an explanation that ignores the instance is perfectly stable. The notebook
[evaluation.ipynb](examples/evaluation.ipynb) shows what each metric notices, and what fools it.

**Which explainers?** SHAP, TreeSHAP (`shap_explainer(..., tree=True)`), LIME and, for the neural networks of
scikit-learn, the gradient-based methods of Captum are ready to use in `xai_evaluation.baselines`.

**A method of your own** is easiest to compare as a function `method(predict, data, x)`. It gets the function to
explain, the background data and the instances, and returns the attributions and the base value. `custom_explainer` does
the rest, so that all metrics can compare it with the others: it deals with log-odds, classes and data frames, and turns
text and dates into numbers for the method.

```python
import numpy as np

from xai_evaluation.baselines import custom_explainer


def occlusion(predict, data, x):
    """How much does the prediction fall if a feature gets its average value?"""
    average, values = data.mean(axis=0), np.empty(x.shape)
    for i in range(x.shape[1]):
        without = x.copy()
        without[:, i] = average[i]
        values[:, i] = predict(x) - predict(without)
    return values, predict(average[None])


explainers["occlusion"] = custom_explainer(model, X_train, occlusion)
```

The metrics also accept any function `explain(X, target)` that returns an array or a data frame with one row of
attributions per instance, for the class in `target`.

**Compare only explanations of the same output.** By default, SHAP and LIME explain the same output as T-Explainer, here
log-odds, if they get the same data. If you set `log_odds`, set it for all of them. An array counts as an explanation of
what the model returns; for a classifier, these are probabilities. The metrics warn if the outputs differ.

**Tables** with text, categories, dates and missing values can be evaluated as they are. LIME does not accept missing
numbers, and TreeSHAP no categories. If you declare `categorical_features`, pass the same ones to T-Explainer,
`lime_explainer` and all metrics but `local_accuracy`, which does not need them.

## How it compares

Medians over public data sets ([`benchmarks/explainers.py`](benchmarks/explainers.py), [all
results](benchmarks/results/explainers.csv), which include 16 synthetic data sets). The first table is about the 26 data
sets with a number or two classes to predict, because the methods of Captum explain another output if there are more
classes. The second one is about all 32. Within a table, all methods explain the same output: the prediction for the 11
regression problems, probabilities for random forests that classify, and log-odds for all other classifiers. The neural
networks have three hidden layers of 64 units (scikit-learn), the boosted trees 150 rounds of depth 4, or 50 with more
than two classes (XGBoost), and the random forests 200 trees (scikit-learn). They were trained with at most 1,200 rows
and explained for up to 100 others. T-Explainer, SHAP and LIME have their default settings, and SHAP compares with 100 
rows of the training data. SHAP with the
fewest evaluations means `max_evals=2 * n_features + 1`. At equal cost, SHAP also compares with fewer rows, so that it
makes as many predictions for 100 instances as T-Explainer, including those for its creation. Integrated Gradients and
DeepLIFT compare with the average instance, Expected Gradients with 500 rows drawn at random, and DeepLIFT SHAP with 100
rows.

PGI and PGU are on a scale from 0 for a random ranking of the features to 1 for SHAP values; higher is better for both.
The correlation should be 1. The error of the sum is relative to the average distance of the predictions from their
mean. Sensitivity is relative to SHAP values; lower is better. Times are processor times for 100 predictions in one
call, after the explainer has been created. The defaults of T-Explainer were chosen with the same data sets, but its
[step](benchmarks/step_size.py) hardly matters for these results, and the number of further values mainly for the third
table.

| Neural networks | PGI | PGU | Correlation | Error of the sum | Sensitivity | Largest difference between runs (`res`) | ms per prediction |
|---|---|---|---|---|---|---|---|
| **T-Explainer** | 1.00 | 1.00 | 0.93 | 0.00 | 0.99 | 0 | 0.07 |
| **T-Explainer**, `attribution="taylor"` | 1.00 | 0.86 | 0.81 | 0.61 | 0.99 | 0 | 0.03 |
| SHAP | 1.00 | 1.00 | 0.94 | 0.00 | 1.00 | 0.26 | 28 |
| SHAP, fewest evaluations | 0.99 | 0.99 | 0.92 | 0.00 | 2.59 | 0.48 | 3.2 |
| SHAP, equal cost | 0.97 | 0.96 | 0.89 | 0.00 | 2.64 | 0.57 | 1.9 |
| LIME | 0.71 | 0.66 | 0.80 | 0.64 | 3.48 | 0.35 | 19 |
| Integrated Gradients | 0.89 | 0.87 | 0.82 | 0.01 | 0.91 | 0 | 0.35 |
| Expected Gradients | 0.99 | 0.97 | 0.93 | 0.07 | 2.00 | 0.19 | 5.3 |
| DeepLIFT | 0.89 | 0.85 | 0.82 | 0.00 | 0.88 | 0 | 0.03 |
| DeepLIFT SHAP | 0.97 | 0.97 | 0.92 | 0.00 | 0.97 | 0 | 1.7 |

| Boosted trees / random forests | PGI | PGU | Correlation | Error of the sum | Sensitivity | ms per prediction |
|---|---|---|---|---|---|---|
| **T-Explainer** | 1.00 / 1.00 | 1.00 / 1.00 | 0.95 / 0.96 | 0.00 / 0.00 | 0.90 / 1.02 | 0.16 / 0.46 |
| **T-Explainer**, `attribution="taylor"` | 0.88 / 0.87 | 0.78 / 0.82 | 0.68 / 0.73 | 0.67 / 0.66 | 0.92 / 1.38 | 0.07 / 0.26 |
| SHAP (TreeSHAP if it supports the model) | 1.00 / 1.00 | 1.00 / 1.00 | 0.95 / 0.96 | 0.00 / 0.00 | 1.00 / 1.00 | 1.3 / 22 |
| LIME | 0.86 / 0.84 | 0.84 / 0.86 | 0.82 / 0.83 | 0.49 / 0.56 | 1.39 / 2.73 | 25 / 66 |

The third table shows how far the attributions are from SHAP values that compare with all rows of the training data, and
how often the same feature is the most important one ([`benchmarks/exact_shap.py`](benchmarks/exact_shap.py), [all
results](benchmarks/results/exact_shap.csv)). TreeSHAP computes these values for 58 of the tree ensembles. For
the 32 neural networks, they are averages over about 20,000 random orders of the features for each instance. At equal
cost, SHAP only gets the predictions of tree ensembles, like T-Explainer. Classifiers are explained for the most
probable class. If there are more than two classes, T-Explainer and SHAP are usually both less accurate for the others.

| Distance from SHAP values / same most important feature | Neural networks | Tree ensembles |
|---|---|---|
| **T-Explainer** | 12 % / 92 % | 9 % / 95 % |
| **T-Explainer**, `attribution="taylor"` | 60 % / 62 % | 75 % / 58 % |
| SHAP (TreeSHAP for tree ensembles) | 13 % / 90 % | 9 % / 94 % |
| SHAP, equal cost | 33 % / 75 % | 25 % / 84 % |
| LIME | 52 % / 61 % | 50 % / 65 % |

- **T-Explainer comes close to SHAP, is fast and free of randomness, and needs nothing but predictions.** For neural
  networks, creating it took about as long as explaining three predictions with SHAP. After that, it was about 200 times
  as fast, if it got many predictions in one call. Altogether, 100 predictions were explained about 30 times as fast, or
  7 times as fast as by SHAP with the fewest evaluations, which is less precise. Its attributions matched the effects of
  the features better than those of LIME, Integrated Gradients and DeepLIFT on nearly all data sets, and better than
  those of DeepLIFT SHAP on 23 and of Expected Gradients on 21 of 26. Unlike these gradient-based methods, it does not
  need a differentiable model.
- **At equal cost, T-Explainer describes the model better than SHAP if there are many instances.** With as many
  predictions for 100 instances, SHAP reached a median correlation of 0.88 for neural networks, and T-Explainer 0.93.
  T-Explainer was better on 30 of all 32 data sets. It also came closer to the SHAP values of the third table for all 32
  networks and all 58 tree ensembles. For about ten instances, both are equally good: SHAP can then afford 100 rows, as
  with the fewest evaluations in the table.
- **Does the metric favor some of them?** The correlation replaces half of the features at a time, which suits methods
  that divide the effect of an interaction equally, as SHAP and T-Explainer do. We also replaced a quarter and three
  quarters of the features ([`benchmarks/subset_size.py`](benchmarks/subset_size.py), [all
  results](benchmarks/results/subset_size.csv)). For neural networks, the median correlation was then 0.92 for
  T-Explainer in both cases, and 0.93 and 0.92 for SHAP. T-Explainer was still better than LIME, Integrated Gradients
  and DeepLIFT on at least 22 of the 26 data sets.
- **Integrated Gradients and DeepLIFT answer another question:** what makes the instance different from the average one,
  instead of from the other rows? If the effects of the features are measured that way, they are better: the median
  correlation is 0.93 for Integrated Gradients and 0.84 for T-Explainer.
- **How accurate are single attributions?** As the third table shows, they are typically about as close to SHAP values
  as those of SHAP with its default settings. They differ from them because both effects are measured at a few values
  and with 100 rows, and because what many features only do together is divided by a rule. T-Explainer hardly ever gave
  an important feature the wrong sign. The distance grows if a neural network overfits: on 28 other data sets, it was
  16 % for the 14 networks that predicted at least as well as with early stopping, and 33 % for the others. For SHAP
  with its default settings, it was 14 and 21 %.

The benchmarks need the extra `dev`. First run `python benchmarks/paper_data.py`: it rebuilds five data sets of the
article, which are skipped otherwise. The other public data are part of scikit-learn or downloaded from OpenML.

## Limits

- Attributions describe the model, not the world. That a feature raises a predicted risk does not mean that changing it
  would lower the real one, and features that depend on each other can share an effect in unexpected ways.
- Attributions do not show which features interact. For this question, use [shapiq](https://arxiv.org/abs/2410.01649).
- T-Explainer changes one feature at a time, so that it cannot divide the joint effect of many features exactly. In our
  benchmark, the remainder was largest for two neural networks: 86 % of the distance between a prediction and the
  average for `higgs`, where many features act together, and 95 % for `superconductivity`, whose features depend
  strongly on each other. Their attributions differed from SHAP values by 33 and 34 %, and those of SHAP with its
  default settings by 20 and 24 %. T-Explainer does not warn about these remainders, because the attributions for both
  networks are more than five times as large. If no change of a single feature shows an interaction, the remainder
  cannot be divided, and T-Explainer warns that the attributions do not add up.
- Attributions can be far from SHAP values without a warning, above all for single decision trees, whose predictions
  change in a few large steps, and for neural networks that overfit: in our tests by up to 59 and 39 % in the median.
- Effects on the probability of a rare class are less accurate than those on its log-odds: with 5 % of the rows in this
  class, attributions of boosted trees typically differed from SHAP values by 31 instead of 14 %, and those of random
  forests, which are explained in probabilities, by 22 %.
- With hundreds of features, attributions are less accurate, too. For boosted trees and a neural network with 500 to
  1,776 features, they differed from SHAP values by 14 to 21 %, and for a random forest by 37 %.
- If features depend strongly on each other, changing one alone creates unusual instances, for which the model may
  return anything.
- Average effects are measured at a limited number of values of every feature, with straight lines in between. Details
  between two of these values are missed: a sharp threshold becomes a short ramp.
- Probabilities close to 1 are rounded. A single one cannot represent log-odds above about 37, or 17 if it is a 32-bit
  number, as from a sigmoid in PyTorch. The probabilities of all classes from a softmax can, and so can the scores that
  many models provide. Otherwise, T-Explainer warns, and you can pass a function that returns the log-odds.

## From the article to the package

| In the article | In the package |
|---|---|
| Expected prediction, φ₀ = E[f(X)] | `explanation.base_values` |
| Importance φᵢ, the partial derivative for normalized data | `TExplainer(..., attribution="gradient")`; `explanation.gradients` has the slopes in the units of the data |
| Terms of the additive model, φᵢ z′ᵢ | `explanation.values` with `attribution="taylor"`, where z′ᵢ is the deviation of a feature from its average. The default also measures average effects, see [How it works](#how-it-works) |
| Additive model, g(z′) = φ₀ + Σ φᵢ z′ᵢ | `explanation.reconstruction`, the base value plus these terms |
| Independence of baselines | Effects are relative to the background data, which take the role of the baselines. The slopes of `attribution="gradient"` have no baseline: the data only determine the size of the windows |
| Local accuracy | By default, attributions add up exactly, instead of approximately, except in the rare case that no change of a single feature shows an interaction, which is reported: compare `explanation.reconstruction` with `explanation.predictions`. `metrics.local_accuracy` measures it for any explainer |
| Missingness | Features that the model ignores get 0. One that matters for other instances but not for this one has a slope of 0, but can get an attribution by default, as from SHAP |
| Centered finite differences, normalized data | The window of [How it works](#how-it-works), relative to the spread of each feature, so that data need not be normalized |
| Search for the displacement h of every instance | `step`, the same for all instances, so that explanations of similar instances can be compared |
| Probabilities as output | `log_odds=False`; the default is log-odds |
| One-hot encoded categories: retraining a copy of the model | `categorical_features`, which compares categories in the model itself |
| PGI of the k most important features, with 0 in their place | `metrics.prediction_gap(..., top_k=k, data=np.zeros((1, X.shape[1])))` |
| RIS, ROS and RES | `metrics.stability`; RIS and ROS divide the average change of the explanation by that of the input or output, or take the largest ratio with `aggregate="max"` |
| SHAP, LIME and gradient-based methods | `xai_evaluation.baselines` |
| Synthetic data | `xai_evaluation.datasets.make_4ft`, `make_clusters` |
| 20-FT, 16-FT, banknote, German credit, HIGGS | `python benchmarks/paper_data.py` writes them to `data` |

## References

- Explainers: [T-Explainer](https://arxiv.org/abs/2404.16495), [SHAP](https://arxiv.org/abs/1705.07874),
  [TreeSHAP](https://arxiv.org/abs/1905.04610), [LIME](https://arxiv.org/abs/1602.04938), [Integrated
  Gradients](https://arxiv.org/abs/1703.01365), [Expected Gradients](https://arxiv.org/abs/1906.10670),
  [DeepLIFT](https://arxiv.org/abs/1704.02685).
- What the default attributions consist of: [partial dependence](https://doi.org/10.1214/aos/1013203451), [individual
  conditional expectation](https://doi.org/10.1080/10618600.2014.907095). The mean of both effects is also the core of
  [HyperSHAP](https://arxiv.org/abs/1907.07713) with depth 1, [ST-SHAP](https://arxiv.org/abs/2312.12115) with one
  layer, [ESENSC](https://arxiv.org/abs/2603.00496) and the rule [H(1, 1)](https://arxiv.org/abs/2612.00325). They
  measure both effects of every instance with every background row, and leave out the remainder or divide it equally. If
  features [interact only in pairs](https://arxiv.org/abs/2309.02417), this mean is the SHAP value. Dividing the
  remainder in proportion to the difference between both effects is related to the [Gately
  value](https://arxiv.org/abs/2208.10189). For a single row of background data, this gives the attributions of
  [Appley](https://doi.org/10.1109/BigData55660.2022.10020352) if the difference has the same sign for all features.
- Metrics: [prediction gaps](https://arxiv.org/abs/2206.11104), [faithfulness
  correlation](https://arxiv.org/abs/2005.00631), [relative stability](https://arxiv.org/abs/2203.06877),
  [sensitivity](https://arxiv.org/abs/1901.09392), [repeated explanations](https://arxiv.org/abs/2106.00461),
  [consistency](https://arxiv.org/abs/1802.06259). The docstrings say how the implementations differ from the original
  definitions, and why.
- Overview of the field: [Explainable Artificial Intelligence (XAI): From Theory to Methods and
  Applications](https://doi.org/10.1109/ACCESS.2024.3409843).

## Development

`src/texplainer` contains T-Explainer. `src/xai_evaluation` contains everything that other methods
can use too: metrics, adapters, synthetic data, and the code that deals with models, data and log-odds. A new method can
become a third package next to them, listed under `packages` in `pyproject.toml`.

```bash
pip install -e ".[dev]"
pytest
ruff check
mypy
```

GitHub runs the tests for every change, on Linux, macOS and Windows ([`tests.yml`](.github/workflows/tests.yml)).

## Citation

If you use the package and consider our work helpful, please cite our papers:

```bibtex
@article{ortigossa2025texplainer,
    title   = {{T-Explainer}: A Model-Agnostic Explainability Framework Based on Gradients},
    author  = {Ortigossa, Evandro S. and Dias, F{\'a}bio F. and Barr, Brian and Silva, Claudio T. and Nonato, Luis Gustavo},
    journal = {IEEE Intelligent Systems},
    volume  = {40},
    number  = {5},
    pages   = {34--44},
    year    = {2025},
    doi     = {10.1109/MIS.2025.3564330}
}

@article{ortigossa2024texplainer,
    title   = {{T-Explainer}: A Model-Agnostic Explainability Framework Based on Gradients}, 
    author  = {Ortigossa, Evandro S and Dias, F{\'a}bio F and Barr, Brian and Silva, Claudio T and Nonato, Luis Gustavo},
    journal = {Preprint arXiv:2404.16495},
    year    = {2024}
}

@article{ortigossa2024explainable,
    title   = {{EXplainable} Artificial Intelligence ({XAI})--{From} Theory to Methods and Applications},
    author  = {Ortigossa, Evandro S. and Gon{\c{c}}alves, Thales and Nonato, Luis Gustavo},
    journal = {IEEE Access},
    volume  = {12},
    pages   = {80799--80846},
    year    = {2024},
    doi     = {10.1109/ACCESS.2024.3409843}
}
```

## Contact
Please let us know if you have any suggestions or find a mistake: 
evortigosa@usp.br or gnonato@icmc.usp.br or submit an issue.
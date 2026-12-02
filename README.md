# Omirbekov Raiymbek | Data Science Portfolio

**Student interested in applied statistics and machine learning**

## About me

I use Python to explore real datasets, test hypotheses, and build models that answer specific questions. My projects cover predictive modeling, statistical analysis, and data collection through web scraping.

## Skills

- **Data collection and cleaning** — Python, pandas, NumPy, web scraping, and public APIs
- **Statistical analysis** — hypothesis testing with SciPy and logistic regression with statsmodels
- **Predictive modeling** — linear regression, random forest, and evaluation against a baseline with scikit-learn
- **Visualization and reproducibility** — Matplotlib and Jupyter Notebook

## Selected projects

| Project | Question and method | Key finding | Files |
| --- | --- | --- | --- |
| **Open Library Book Ratings** | Can basic book details predict reader ratings? We compared linear regression and a random forest with a baseline that predicts the average training-set rating. | On 2,578 held-out book records, the random forest reduced prediction error only slightly, from 0.658 to 0.649 rating points. | [Notebook](projects/books/book-ratings.ipynb) · [Data](projects/books/Cleaned_Books_8449.csv) · [Chart](projects/books/book-model-error.png) |
| **Bank Marketing** | Are higher account balances associated with term-deposit subscriptions? I used logistic regression on 45,211 Portuguese bank marketing records. | An additional €1,000 in balance was associated with 2.7% higher odds of subscription after accounting for campaign contacts, housing loan status, and previous campaign outcome. | [Notebook](projects/bank/bank-marketing.ipynb) · [Data](projects/bank/bank-full.csv) · [Chart](projects/bank/bank-balances.png) |
| **MAPPA vs. Madhouse** | Do the two studios’ titles receive different average ratings on YummyAnime? We ran a two-sample t-test on a refreshed sample of 387 rated titles. | MAPPA averaged 7.55 and Madhouse averaged 7.03 out of 10. The difference was statistically significant in this sample (p < 0.001). | [Notebook](projects/anime/anime-ratings.ipynb) · [Data](projects/anime/yummyanime_studios.csv) · [Chart](projects/anime/anime-studio-ratings.png) |

### Team credits

- **Open Library Book Ratings** — Rustem Mustafin, Mukhammedgali Aidarbek, Nurkeldy Sultanbekov, and Omirbekov Raiymbek.
- **MAPPA vs. Madhouse** — Myrsym Alibi and Omirbekov Raiymbek.

The original YummyAnime presentation used a top-ranked sample in which Madhouse averaged higher. The notebook reports results from a refreshed sample collected from the two studio catalogs.

## Run the notebooks

From the portfolio folder, install the dependencies and start Jupyter.

```bash
python -m pip install -r requirements.txt notebook
jupyter notebook
```

Open a notebook in its project folder and select **Run All**. Keep the accompanying CSV in the same folder as the notebook.

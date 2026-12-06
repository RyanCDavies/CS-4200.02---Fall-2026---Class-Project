# CS 4200.02 Assignment 3

This local browser application follows the supplied project walkthrough: six prior-session features plus LLM sentiment feed a ReLU neural-network return regressor trained with Adam. It includes chronological purged splits, training-only normalization, validation early stopping, live loss curves, and an ablation with sentiment zeroed. FastAPI streams progress and epoch updates to the browser over a WebSocket. NumPy is required for training; yfinance is used for downloads. A1's planner and A2's forest have been translated into Python; no JavaScript runtime or scikit-learn is needed by the app.

## Run

```powershell
python -m pip install -r requirements.txt
python webapp.py
```

The app starts a server bound to `127.0.0.1:8000` and opens the dashboard in your browser. If it does not open automatically, visit `http://127.0.0.1:8000`. The server accepts connections only from this computer; do not expose it to a public network. Upload CSVs in the Data panel or use the included demo data. Price CSV columns: `date,symbol,close,volume`. News CSV columns: `date,symbol,headline` (the loader also accepts common `ticker`, `title`, and `text` names). Uploads remain local in the ignored `data_cache` directory.

Configure data, evaluation, and portfolio options in the sidebar, then click **Run whole pipeline**. The dashboard groups the key output into Overview, Evaluation, Sentiment, Portfolio & trades, and Live activity views. Progress, logs, and per-epoch losses stream to the browser while training runs.

The Live activity view includes the raw feature and label preview: one labeled row per stock for each split, with decision date, label-end date, all six raw historical features, sentiment, and the forward return in decimal units. These values are shown before normalization.

### Historical sentiment evaluation

To evaluate sentiment rather than only the latest headlines, upload a historical news CSV that covers the price-history period. It must contain `date,symbol,headline` rows; publication dates must reflect when each headline was available. Downloaded Yahoo news is recent-only and is not sufficient for historical training. Enable **Score headlines with local Qwen** to score eligible headlines. The pipeline reports scored-row coverage, nonzero scores, and distinct score values for each split; it flags a training split with no sentiment variation because the ANN cannot learn that feature from constant values.

`historical_news_fixture.csv` is a small AAPL/MSFT smoke-test fixture with one paraphrased earnings-release summary per company per quarterly release date in 2023–2024. Each row links to the official company release. Choose it in **News CSV** to test CSV loading and sentiment flow. It is intentionally sparse and consists only of company announcements; it is not representative news coverage and must not be used to claim predictive accuracy.

The **Max sentiment weight** field sets a nonnegative bound. The app tests 41 weights across the symmetric range from negative to positive bound, selects the one with the lowest validation MSE, then evaluates that fixed weight out of sample. The overlay is applied to the price-only ANN forecast; the learned ANN sentiment feature is evaluated separately and marked unavailable when training has no score variation. This avoids applying an unlearned sentiment input to predictions.

The three-fold expanding walk-forward evaluation retrains on progressively later data, retunes the overlay weight on each fold's validation segment, and reports held-out direction accuracy, return MSE, and the mean 20-session return of the daily top picks (gross, before fees). Use sufficient historical news and prices across all periods. These metrics measure this dataset and model configuration; they do not guarantee future profitability or prove that Qwen sentiment generalizes to other periods.

**Epochs per model** runs exactly the requested number by default and retains the final weights. The sentiment comparison trains two models, each with that count. Enable **Early stopping (patience 10)** to treat the count as a maximum and restore the best validation checkpoint, following the walkthrough's recommended stopping policy. The activity view shows epoch losses; the other dashboard views keep the key metrics and portfolio outputs separate from verbose logs.

## Download real historical prices

```powershell
python -m pip install -r requirements.txt
python webapp.py
```

Enter tickers (for example `AAPL, MSFT, GOOGL, AMZN`) and start/end dates in the Data panel, then click **Download / load prices**. The end date is exclusive. Downloads use adjusted daily closing prices and volume through [yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html). Adjusted historical closes are training data, not live executable quotes.

The app saves `date,symbol,close,volume` CSV files in `data_cache` beside the application and automatically selects the resulting CSV for training. Identical ticker/date requests reuse the cache without a network request or yfinance installation. Check **Refresh cache** to fetch again; failed or partial downloads do not replace a previous cache. You can also upload a price CSV from the browser. Yahoo errors and rate limits are reported in the dashboard.

Review the displayed data range and set training/validation split dates inside it, leaving enough history for features and the 20-trading-day label, then click **Run whole pipeline**. News remains a separate CSV input. Real tickers without supplied headlines get neutral sentiment, not fictional demo news.

## Local Qwen mode (no API key)
 
### Download news

Enter the same tickers used for prices, set **Recent headlines per ticker** (1–100), and click **Download news**. The app uses yfinance's [get_news](https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_news.html) to fetch recent ticker-associated headlines. It strips HTML, decodes entities, normalizes whitespace, removes duplicate titles per symbol/day, and skips entries lacking a reliable publication timestamp. It preserves publisher, source URL, and UTC publication time alongside the compatible `date,symbol,headline` fields.

CSV files are stored in `data_cache/news` and automatically selected for the run. Repeating the same request reuses the saved file offline; check **Refresh cache** to fetch newer headlines. Download exceptions and all-empty results preserve any previous cache. Empty individual tickers are reported. Preview headlines and the publication range appear in Live activity.

Enable **Score headlines with local Qwen** and run the pipeline to score the downloaded text. Downloading alone does not enable the LLM or start training. Date-only filtering conservatively excludes all decision-day news. Recent news is not a historical archive: it will not supply sentiment for old training/test dates. The seven-day pre-decision filter remains enforced; missing eligible news means zero sentiment.

### Import historical GDELT news

The app can download and import GDELT Global Knowledge Graph archives without an API key. Click **Download news** after entering tickers and the price date range; the app downloads the matching GKG archives, caches them in `data_cache/gdelt`, extracts matching company headlines, and creates the normalized news CSV automatically. **GDELT sampling** defaults to monthly to reduce network and storage use; weekly and daily modes are also available. A previously uploaded GDELT `.gkg.csv.zip` or CSV may still be selected if preferred. The **News source** modes are:

- **GDELT only** uses the selected archive files.
- **GDELT + Yahoo** imports the archive and supplements it with Yahoo's recent headlines.
- **Yahoo only** preserves the original recent-news behavior.

Set the GDELT archive files to cover the same dates as the price data. The importer reads the publication date, URL, publisher, organization mentions, and `<PAGE_TITLE>` headline from each GKG record, filters records to the selected tickers/date range, removes duplicates, and writes the normalized CSV into `data_cache/news`. Since GDELT usually names a company rather than its ticker, enter aliases such as `AAPL=Apple;MSFT=Microsoft` in **GDELT aliases**. The importer keeps only headlines published before each decision date; Qwen scoring still uses the existing seven-day lookback and never uses same-day news.

GDELT raw archives are large, so monthly sampling downloads one archive per calendar month, weekly sampling downloads one per seven-day interval, and daily sampling downloads every date. Unsampled dates remain neutral; no sentiment interpolation is performed. The dashboard reports scored sentiment coverage separately for training, validation, and test rows. Cached files are reused on later runs. Older GKG records may not contain a page title; those records are skipped because a URL alone is not useful input for headline sentiment.
 

Install [Ollama](https://ollama.com/download/windows), then download the default model once (requires internet):

```powershell
ollama pull qwen2.5:3b
python webapp.py
```

Keep Ollama running and enable **Score headlines with local Qwen** in the browser. If Ollama is not running, start `ollama serve` in a separate terminal. The app calls `http://127.0.0.1:11434/api/chat` for headline sentiment and the final explanation. After the model download, inference runs locally without internet or an API key. First model loading may be slow; each request has a 180-second timeout.

To use a different downloaded Qwen model, set `$env:OLLAMA_MODEL = "your-model-tag"` before launching the app. Uncheck the toggle for zero sentiment and a template explanation with no model server required, as required by the walkthrough. Failed sentiment requests also return zero and an offline reason. Each row uses at most 12 headlines from the preceding seven days, strictly excluding the decision day; date-only CSV timestamps are conservatively filtered by day. Identical headline sets reuse scores during the run. Historical sentiment may require many local model calls. The exact explanation prompt is available in the Live activity view; check model prose against the computed plan.

API reference: [Ollama chat endpoint](https://docs.ollama.com/api/chat).

### Explanation validation

The app generates approved explanations directly from computed trades, fees, remaining cash, and achieved holdings. Qwen selects and copies one; only an exact match after whitespace normalization is accepted. This deliberately constrains wording because keyword/number checks cannot reliably validate unrestricted prose. Any extra claim, changed amount/action, malformed response, or request failure uses the detailed code-generated template. Zero-trade plans and tolerance-adjusted holdings are handled explicitly. The dashboard shows the validation mode/reason and the Live activity view includes the actual prompt; `result.explanation_audit` preserves the raw response for auditing without displaying rejected prose as the explanation. Sentiment scoring still uses Qwen's interpretation of the headlines.

Run `python -m unittest test_explanation -v` for contradiction, wrong-number/action, no-trade, timeout and approved-output tests.

## Submission screenshots

Run the app with demo data, click **Run whole pipeline**, and capture the completed dashboard. No network access is required for the screenshot run.

## Walkthrough alignment and remaining integration

- Features: ret5, ret20, prior close/MA50, MA20/MA50, volume/average20, volatility20, sentiment. Numeric windows end strictly before the decision session. Labels are close[t+20]/close[t]-1. Rows whose labels cross a split boundary are purged using actual symbol sessions, not a five-calendar-day approximation.
- Network: configurable hidden layers (default 32,16), ReLU, linear output, MSE, Adam; optional early stopping with patience 10 and restoration of the best validation weights. Both ablation runs use identical seeds. Detailed fitted means/stds and transformed training means stream to Live activity. Test direction accuracy is reported for all models; return MSE is reported for regressors.
- Latest portfolio: uses the latest common feature-ready date, including rows without future labels. Adjusted daily closes are simulated execution prices, not live quotes. The price-only ANN forecast is adjusted by the sentiment weight selected on validation; the ANN with sentiment as an input is evaluated separately.
- Holdings: enter JSON such as `{"AAPL": 10, "MSFT": 5}`. Cash means uninvested cash. Set **Trade quantities** to comma-separated positive whole-share amounts (default `1,10,100`) to choose the quantities the A* planner may buy or sell. The planner uses cents-based arithmetic, nonnegative cash/shares, sell-only flags, and percentage tolerance. Enter sell-only tickers separately and set tolerance to zero for exact goals. Requested and achieved holdings are displayed separately. Search is capped at 300,000 explored states; failure is reported, not silently replaced with a nonoptimal plan.
- `a1_planner.py` translates the submitted `planner.js` and applies the configured trade quantities. Its admissible heuristic sums per-stock shortest legal trade distances ignoring cash. Immutable parent links make reconstruction independent of later state updates.
- `a2_forest.py` translates the submitted `picker.js` CART and forest: bootstrap sampling, two randomly selected features per split, weighted Gini, minimum two rows per child, majority votes/ties up, and the original seed-42 random generator. Trees and depth are sidebar controls. Forest train/test direction accuracy is shown. Features now use A2's sample volatility and skip zero-average-volume windows.
- Assignment 3 takes precedence where tasks differ: the ANN predicts continuous returns and determines ranking together with sentiment; the A2 classifier is a comparison model. Three purged chronological splits and the latest common decision date remain. Equal-dollar allocation extends A2's lot-fee reservation to existing holdings with a conservative liquidation-plus-repurchase fee bound. Sell-only stocks are excluded from new picks. This can leave extra cash; A* still finds the cheapest legal path to the chosen goal/tolerance. Downloaded adjusted closes remain explicitly labeled simulated execution prices.
- The LSTM notebook is an illustrative alternative, not a requirement to replace the walkthrough's feed-forward ANN. Its full-data scaler fitting and RMSE expression (`sqrt(mean(error)**2)`) should not be copied: they leak data and compute absolute mean error, respectively.
- Local Qwen live inference was verified with cached real Yahoo headlines published November 26, 2026 and a November 27 decision date for AAPL/MSFT. Both 30-epoch ANN runs, live sentiment and explanation, and legal cash balances completed. Historical training sentiment is still zero in this recent-news test, so it does not establish an LLM training benefit. Submission screenshots remain outstanding.

`python verify_qwen_run.py` repeats that dated integration run using `data_cache/news/75ea0783266ee5636a0f.csv` and local Qwen. The cached CSV must exist (it is not committed). Outputs `qwen_run_output.txt` and `qwen_run_audit.json` contain the preview, results, eligible headlines and actual model prompts/responses. These generated files are ignored by Git. Review Qwen's reasoning as well as its numbers: a score may be valid JSON but its wording may be imprecise.

Unit tests: `python -m unittest discover -v` runs the full suite, including engine, download, explanation, GDELT, news, and translation tests. The supported interface is the local FastAPI browser dashboard started with `python webapp.py`.

Translation tests: `python -m unittest test_translations -v`. Optional developer-only `python verify_translation_parity.py` uses Node and the original ZIPs in the sibling Assignment 1/2 directories; it matched 11 planner scenarios and all 120 forest vote fractions on a seeded test dataset. Node is not used by the application. Full GUI verification after integration produced 12 legal lot trades, $59.40 fees and $521.56 remaining cash on the four-stock 2023–2024 test.

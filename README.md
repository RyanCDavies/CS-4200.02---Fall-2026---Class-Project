# CS 4200.02 Assignment 3

This Tkinter application follows the supplied project walkthrough: six prior-session features plus LLM sentiment feed a ReLU neural-network return regressor trained with Adam. It includes chronological purged splits, training-only normalization, validation early stopping, live loss curves, and an ablation with sentiment zeroed. NumPy and scikit-learn are required for training; yfinance is used for downloads.

## Run

```powershell
python -m pip install -r requirements.txt
python app.py
```

Choose `demo` for offline data, or select CSV files. Price CSV columns: `date,symbol,close,volume`. News CSV columns: `date,symbol,headline` (the loader also accepts common `ticker`, `title`, and `text` names).

Set the split dates, hidden layers such as `16,8`, learning rate, epochs, sentiment weight, number of picks, cash, and fee, then click **Run whole pipeline**. The output shows data ranges, normalization, model comparison, predictions, sentiment, goal portfolio, trade plan, and an auditable explanation.

**Epochs per model** runs exactly the requested number by default and retains the final weights. The sentiment comparison trains two models, each with that count. Enable **Early stopping (patience 10)** to treat the count as a maximum and restore the best validation checkpoint, following the walkthrough's recommended stopping policy. The status and output distinguish epochs completed from the best validation epoch. Every epoch's losses remain in the output. Tables use fixed-width columns with horizontal/vertical scrollbars to preserve spacing.

## Download real historical prices

```powershell
python -m pip install -r requirements.txt
python app.py
```

Enter tickers (for example `AAPL, MSFT, GOOGL, AMZN`) and start/end dates, then click **Download / load cache**. The end date is exclusive. Downloads use adjusted daily closing prices and volume through [yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html). Adjusted historical closes are training data, not live executable quotes.

The app saves `date,symbol,close,volume` CSV files in `data_cache` beside the application and automatically selects the resulting CSV for training. Identical ticker/date requests reuse the cache without a network request or yfinance installation. Check **Refresh cache** to fetch again; failed or partial downloads do not replace a previous cache. You can also choose any cached file with **Choose prices**. Yahoo errors and rate limits are reported in the GUI.

Review the displayed data range and set training/validation split dates inside it, leaving enough history for features and the 20-trading-day label, then click **Run whole pipeline**. News remains a separate CSV input. Real tickers without supplied headlines get neutral sentiment, not fictional demo news.

## Local Qwen mode (no API key)
 
### Download news

Enter the same tickers used for prices, set **Recent headlines per ticker** (1–100), and click **Download news**. The app uses yfinance's [get_news](https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_news.html) to fetch recent ticker-associated headlines. It strips HTML, decodes entities, normalizes whitespace, removes duplicate titles per symbol/day, and skips entries lacking a reliable publication timestamp. It preserves publisher, source URL, and UTC publication time alongside the compatible `date,symbol,headline` fields.

CSV files are stored in `data_cache/news` and automatically selected in **News CSV**. Repeating the same request reuses the saved file offline; check **Refresh cache** to fetch newer headlines. Download exceptions and all-empty results preserve any previous cache. Empty individual tickers are reported. Preview headlines and the publication range appear in the output pane.

Enable **Use local Qwen (Ollama)** and run the pipeline to score the downloaded text. Downloading alone does not enable the LLM or start training. Date-only filtering conservatively excludes all decision-day news. Recent news is not a historical archive: it will not supply sentiment for old training/test dates. The seven-day pre-decision filter remains enforced; missing eligible news means zero sentiment.
 

Install [Ollama](https://ollama.com/download/windows), then download the default model once (requires internet):

```powershell
ollama pull qwen2.5:3b
python app.py
```

Keep Ollama running and enable **Use local Qwen (Ollama)** in the GUI. If Ollama is not running, start `ollama serve` in a separate terminal. The app calls `http://127.0.0.1:11434/api/chat` for headline sentiment and the final explanation. After the model download, inference runs locally without internet or an API key. First model loading may be slow; each request has a 180-second timeout.

To use a different downloaded Qwen model, set `$env:OLLAMA_MODEL = "your-model-tag"` before launching the app. Uncheck the toggle for zero sentiment and a template explanation with no model server required, as required by the walkthrough. Failed sentiment requests also return zero and an offline reason. Each row uses at most 12 headlines from the preceding seven days, strictly excluding the decision day; date-only CSV timestamps are conservatively filtered by day. Identical headline sets reuse scores during the run. Historical sentiment may require many local model calls. The exact explanation prompt is displayed; check model prose against the computed plan.

API reference: [Ollama chat endpoint](https://docs.ollama.com/api/chat).

## Submission screenshots

Run the app with demo data, maximize the window, click **Run whole pipeline**, and capture the completed window showing the sections in the output pane. No network access is required for the screenshot run.

## Walkthrough alignment and remaining integration

- Features: ret5, ret20, prior close/MA50, MA20/MA50, volume/average20, volatility20, sentiment. Numeric windows end strictly before the decision session. Labels are close[t+20]/close[t]-1. Rows whose labels cross a split boundary are purged using actual symbol sessions, not a five-calendar-day approximation.
- Network: configurable hidden layers (default 32,16), ReLU, linear output, MSE, Adam; optional early stopping with patience 10 and restoration of the best validation weights. Both ablation runs use identical seeds. The GUI prints fitted means/stds and transformed training means. Test direction accuracy is reported for all models; return MSE is reported for regressors.
- Latest portfolio: uses the latest common feature-ready date, including rows without future labels. Adjusted daily closes are simulated execution prices, not live quotes. Sentiment weight adds an explicit ranking adjustment on top of the network prediction, preserving the original assignment's ranking control.
- Holdings: enter JSON such as `{"AAPL": 10, "MSFT": 5}`. Cash means uninvested cash. Allocation uses cash plus holdings value, reserves fees, and rounds down to whole shares. The planner sells before buying and prints running cash. Under the documented fixed-fee, unlimited-lot model, one trade per changed symbol gives the minimum fee. Different A1 constraints may require a different search algorithm.
- **Original A1/A2 source is not supplied.** The app explicitly labels its planner and sklearn RandomForestClassifier as replacements. To satisfy literal reuse, integrate your actual planner and forest. The current replacements do not prove equivalence to those assignments.
- The LSTM notebook is an illustrative alternative, not a requirement to replace the walkthrough's feed-forward ANN. Its full-data scaler fitting and RMSE expression (`sqrt(mean(error)**2)`) should not be copied: they leak data and compute absolute mean error, respectively.
- Local Qwen live inference and submission screenshots still require verification. Zero-news/offline ablations intentionally give identical predictions and do not measure LLM benefit.

Verification: `python -m unittest test_engine test_download -v`; `python verify_real_run.py` exercises actual Tkinter callbacks with cached/downloaded 2023–2024 real history and saves `real_run_output.txt`.

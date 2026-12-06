"""Walkthrough-aligned features, validation, models and portfolio simulation."""
import copy
import json
import math
from datetime import timedelta
import numpy as np

FEATURES = ['ret5', 'ret20', 'px/ma50', 'ma20/ma50', 'vol/avg20', 'volatility20', 'sentiment']


def dataset(prices):
    groups = {}
    for bar in prices:
        if not math.isfinite(bar.close) or bar.close <= 0 or not math.isfinite(bar.volume) or bar.volume < 0:
            raise ValueError('Prices must be positive and volume nonnegative and finite.')
        groups.setdefault(bar.symbol, []).append(bar)
    rows = []
    for symbol, bars in groups.items():
        bars.sort(key=lambda b: b.day)
        if len({b.day for b in bars}) != len(bars):
            raise ValueError('Duplicate dates for ' + symbol)
        for i in range(50, len(bars)):
            # Decision is before this session: every feature ends at prior close.
            c = np.array([b.close for b in bars[i-50:i]])
            v = np.array([b.volume for b in bars[i-20:i]])
            ma50, ma20 = c.mean(), c[-20:].mean()
            if v.mean()==0: continue
            x = [c[-1]/c[-6]-1, c[-1]/c[-21]-1, c[-1]/ma50,
                 ma20/ma50, v[-1]/v.mean(), np.std(c[-20:]/c[-21:-1]-1,ddof=1), 0.0]
            end = bars[i+20] if i+20 < len(bars) else None
            rows.append(dict(day=bars[i].day, symbol=symbol, price=bars[i].close,
                             x=x, y=end.close/bars[i].close-1 if end else None,
                             label_end=end.day if end else None))
    return sorted(rows, key=lambda r: (r['day'], r['symbol']))


def split(rows, train_end, val_end, test_end=None):
    if train_end >= val_end:
        raise ValueError('Training end must precede validation end.')
    # Purge every forward label crossing a boundary (20 actual symbol sessions).
    train = [r for r in rows if r['label_end'] and r['label_end'] <= train_end]
    val = [r for r in rows if r['day'] > train_end and r['label_end'] and r['label_end'] <= val_end]
    test = [r for r in rows if r['day'] > val_end and r['y'] is not None and
            (test_end is None or r['label_end'] <= test_end)]
    if not all([train, val, test]):
        raise ValueError('Not enough history for 50-session features, 20-session labels and three purged splits.')
    return train, val, test


def sentiment_coverage(rows):
    available = [r for r in rows if r.get('sentiment_available', False)]
    values = [r['x'][6] for r in available]
    return dict(rows=len(rows), scored=len(available),
                nonzero=sum(abs(value) > 1e-12 for value in values),
                distinct=len({round(value, 8) for value in values}))


def walk_forward_splits(rows, train_end, val_end, folds=3):
    latest_label_end = max((r['label_end'] for r in rows if r['label_end']), default=None)
    if latest_label_end is None or latest_label_end <= val_end:
        return [], ['No labeled dates remain after validation for walk-forward testing.']
    step_days = math.ceil((latest_label_end - val_end).days / folds)
    results, skipped = [], []
    for index in range(folds):
        offset = timedelta(days=index * step_days)
        fold_train_end = train_end + offset
        fold_val_end = val_end + offset
        fold_test_end = min(latest_label_end, val_end + timedelta(days=(index + 1) * step_days))
        try:
            parts = split(rows, fold_train_end, fold_val_end, fold_test_end)
        except ValueError as exc:
            skipped.append('Fold %d skipped: %s' % (index + 1, exc))
            continue
        results.append((index + 1, fold_train_end, fold_val_end, fold_test_end, parts))
    return results, skipped


def tune_sentiment_weight(predictions, sentiments, actual, limit):
    if limit < 0 or not math.isfinite(limit):
        raise ValueError('Sentiment weight limit must be finite and nonnegative.')
    candidates = np.linspace(-limit, limit, 41) if limit else np.array([0.0])
    return float(min(candidates, key=lambda weight: (
        float(np.mean((predictions + weight * sentiments - actual) ** 2)),
        abs(weight), weight)))


def regression_metrics(actual, predictions):
    return (float(np.mean((predictions > 0) == (actual > 0))),
            float(np.mean((predictions - actual) ** 2)))


def top_pick_return(rows, predictions, count):
    by_day = {}
    for row, prediction in zip(rows, predictions):
        by_day.setdefault(row['day'], []).append((prediction, row['y']))
    daily_returns = []
    for candidates in by_day.values():
        picks = sorted(candidates, key=lambda item: item[0], reverse=True)[:count]
        if picks:
            daily_returns.append(float(np.mean([actual for _, actual in picks])))
    return float(np.mean(daily_returns)) if daily_returns else float('nan')


def fit_ann_pair(train, validation, hidden, lr, epochs, early_stopping, curve_callback):
    y = np.array([r['y'] for r in train])
    vy = np.array([r['y'] for r in validation])
    models = []
    for enabled in [False, True]:
        train_x = np.array([r['x'] for r in train])
        val_x = np.array([r['x'] for r in validation])
        if not enabled:
            train_x[:, 6] = 0
            val_x[:, 6] = 0
        mean, scale = train_x.mean(axis=0), train_x.std(axis=0)
        scale[scale < 1e-9] = 1
        train_x, val_x = (train_x - mean) / scale, (val_x - mean) / scale
        name = 'ANN + sentiment' if enabled else 'ANN zero sentiment'
        model = Network(hidden, lr, epochs, early_stopping=early_stopping)
        model.fit(train_x, y, val_x, vy,
                  lambda epoch, train_loss, val_loss: curve_callback(name, epoch, train_loss, val_loss))
        models.append(dict(net=model, mean=mean, scale=scale,
                           validation_prediction=model.predict(val_x)))
    return models


def predict_ann(model, rows, zero_sentiment=False):
    features = np.array([r['x'] for r in rows])
    if zero_sentiment:
        features[:, 6] = 0
    features = (features - model['mean']) / model['scale']
    return model['net'].predict(features)


class Sentiment:
    def __init__(self, headlines, enabled, caller):
        self.headlines, self.enabled, self.caller = headlines, enabled, caller
        self.cache = {}
        self.failure = None

    def score(self, row):
        if not self.enabled:
            return 0.0, 'offline'
        if self.failure:
            return 0.0, 'offline: ' + self.failure
        selected = sorted([h for h in self.headlines if h.symbol == row['symbol'] and
                           row['day']-timedelta(days=7) <= h.day < row['day']], key=lambda h: h.day)[-12:]
        assert all(h.day < row['day'] for h in selected)
        if not selected:
            return 0.0, 'No headlines in prior 7 days'
        key = (row['symbol'], tuple((str(h.day), h.text) for h in selected))
        if key not in self.cache:
            prompt = 'Score supplied financial headlines. Return JSON {"sentiment": number from -1 to 1, "reason": "12 words maximum"}. Stock: ' + row['symbol'] + '. Headlines: ' + json.dumps(key[1])
            try:
                answer = self.caller(prompt)
                score = float(answer['sentiment'])
                if not math.isfinite(score) or not isinstance(answer['reason'], str):
                    raise ValueError('Invalid sentiment JSON')
                self.cache[key] = (max(-1, min(1, score)), ' '.join(answer['reason'].split()[:12]))
            except Exception as exc:
                self.failure = str(exc)
                self.cache[key] = (0.0, 'offline: ' + str(exc))
        return self.cache[key]


class Network:
    def __init__(self, hidden, lr, epochs, early_stopping=False):
        self.hidden, self.lr, self.epochs = hidden, lr, epochs
        self.early_stopping = early_stopping

    def predict(self, x):
        a = np.asarray(x)
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            a = a @ w + b
            if i < len(self.w)-1:
                a = np.maximum(a, 0)
        return a.ravel()

    def fit(self, x, y, vx, vy, callback):
        rng = np.random.default_rng(7)
        dims = [x.shape[1]] + self.hidden + [1]
        self.w = [rng.normal(0, math.sqrt(2/a), (a,b)) for a,b in zip(dims, dims[1:])]
        self.b = [np.zeros(b) for b in dims[1:]]
        params = self.w + self.b
        m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
        best, stale, step = float('inf'), 0, 0
        for epoch in range(1, self.epochs+1):
            for ids in np.array_split(rng.permutation(len(x)), max(1, math.ceil(len(x)/32))):
                acts = [x[ids]]
                for i, (w,b) in enumerate(zip(self.w, self.b)):
                    z = acts[-1] @ w + b
                    acts.append(np.maximum(z, 0) if i < len(self.w)-1 else z)
                delta = 2*(acts[-1] - y[ids,None])/len(ids)
                gw, gb = [None]*len(self.w), [None]*len(self.b)
                for i in reversed(range(len(self.w))):
                    gw[i], gb[i] = acts[i].T @ delta, delta.sum(axis=0)
                    delta = (delta @ self.w[i].T) * (acts[i] > 0)
                step += 1
                for j, (p,g) in enumerate(zip(params, gw+gb)):
                    g = np.clip(g, -10, 10)
                    m[j] = .9*m[j]+.1*g; v[j] = .999*v[j]+.001*g*g
                    p -= self.lr*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
            train_loss = float(np.mean((self.predict(x)-y)**2))
            val_loss = float(np.mean((self.predict(vx)-vy)**2))
            if not math.isfinite(train_loss+val_loss):
                raise ValueError('Training diverged; reduce learning rate.')
            callback(epoch, train_loss, val_loss)
            if val_loss < best-1e-8:
                best, stale = val_loss, 0
                saved = copy.deepcopy((self.w,self.b)); self.best_epoch = epoch
            else:
                stale += 1
            self.epochs_completed = epoch
            if self.early_stopping and stale >= 10:
                break
        self.stop_reason = 'validation patience exhausted' if self.epochs_completed < self.epochs else 'requested epoch count reached'
        if self.early_stopping:
            self.w, self.b = saved


def section(log, title):
    log('\n' + '=' * 88 + '\n' + title + '\n' + '=' * 88)


def table(log, headers, rows):
    rows = [[str(v) for v in row] for row in rows]
    widths = [max(len(h), max((len(row[i]) for row in rows), default=0)) for i,h in enumerate(headers)]
    def line(row): return '  '.join(value.ljust(width) for value,width in zip(row,widths))
    log(line(headers))
    log(line(['-'*w for w in widths]))
    for row in rows: log(line(row))


from a1_planner import plan, allocate, cents
from a2_forest import Forest


def parse_trade_quantities(value):
    if not isinstance(value, str):
        raise ValueError('Trade quantities must be comma-separated positive whole numbers, for example 1,10,100.')
    parts = value.split(',')
    if not parts or any(not part.strip() for part in parts):
        raise ValueError('Trade quantities must be comma-separated positive whole numbers, for example 1,10,100.')
    try:
        quantities = [int(part.strip()) for part in parts]
    except ValueError as exc:
        raise ValueError('Trade quantities must be comma-separated positive whole numbers, for example 1,10,100.') from exc
    if any(quantity <= 0 for quantity in quantities):
        raise ValueError('Trade quantities must be positive whole numbers.')
    return tuple(sorted(set(quantities), reverse=True))

def run(settings, llm, log, curve, caller, load_prices, load_news, parse_day):
    prices = load_prices('' if settings['prices']=='demo' else settings['prices'])
    if not prices:
        raise ValueError('Price file is empty.')
    symbols = sorted({b.symbol for b in prices})
    news = load_news('' if settings['news']=='demo' else settings['news'], symbols)
    rows = dataset(prices)
    train_end, val_end = parse_day(settings['train_end']), parse_day(settings['val_end'])
    tr, va, te = split(rows, train_end, val_end)
    hidden = [int(h.strip()) for h in settings['hidden'].split(',')]
    lr, epochs = float(settings['lr']), int(settings['epochs'])
    cash, fee, weight_limit = float(settings['cash']), float(settings['fee']), float(settings['weight'])
    count = int(settings['picks'])
    trade_quantities = parse_trade_quantities(settings.get('trade_quantities','1,10,100'))
    if not hidden or any(h <= 0 or h > 512 for h in hidden) or not 0 < lr <= 1 or not 0 < epochs <= 10000 or not 0 < count <= len(symbols) or not all(math.isfinite(v) for v in [cash,fee,weight_limit]) or cash < 0 or fee < 0 or weight_limit < 0:
        raise ValueError('Invalid network, cash, fee, weight or stock-count settings.')
    current = json.loads(settings.get('holdings','{}'))
    sell_only=set(settings.get('sell_only','').upper().replace(',',' ').split())
    if not sell_only.issubset(symbols): raise ValueError('Sell-only tickers must be in loaded prices.')
    tolerance=float(settings.get('tolerance','0'))
    if not math.isfinite(tolerance) or not 0<=tolerance<=100: raise ValueError('Tolerance must be 0–100 percent.')
    if not isinstance(current,dict) or any(s not in symbols or type(q) is not int or q < 0 for s,q in current.items()):
        raise ValueError('Holdings must be JSON mapping loaded symbols to nonnegative whole shares.')
    section(log,'DATA')
    log('%d price rows | %s to %s\nSymbols: %s\nNews rows: %d' % (len(prices),min(b.day for b in prices),max(b.day for b in prices), ', '.join(symbols),len(news)))
    for s in symbols:
        log('%s headlines: %d' % (s,sum(h.symbol==s for h in news)))
    section(log,'FEATURES AND DATE SPLITS')
    log('Features: '+', '.join(FEATURES)+'\nAll numeric windows and headlines precede decision date. Label: close[t+20]/close[t]-1.')
    for name, block in [('Train',tr),('Validation',va),('Test',te)]:
        log('%s: %s to %s (%d rows)' % (name,block[0]['day'],block[-1]['day'],len(block)))
    log('Embargo: purged 20-session forward labels crossing train/validation boundaries.')
    sentiment = Sentiment(news,llm,caller)
    for row in rows:
        row['x'][6], row['reason'] = sentiment.score(row)
        row['sentiment_available'] = row['reason'] != 'offline' and not row['reason'].startswith('offline:') and row['reason'] != 'No headlines in prior 7 days'
    section(log, 'SENTIMENT COVERAGE')
    coverage_by_split = {}
    for name, block in [('Train',tr),('Validation',va),('Test',te)]:
        coverage = sentiment_coverage(block)
        coverage_by_split[name.lower()] = coverage
        percent = 100 * coverage['scored'] / coverage['rows'] if coverage['rows'] else 0
        log('%s: scored %d/%d rows (%.1f%%); nonzero scores %d; distinct scored values %d' %
            (name,coverage['scored'],coverage['rows'],percent,coverage['nonzero'],coverage['distinct']))
    train_has_sentiment_signal = coverage_by_split['train']['distinct'] > 1
    if not train_has_sentiment_signal:
        log('WARNING: training has no sentiment-score variation; the ANN cannot learn a sentiment effect from these rows.')
    if not llm:
        log('WARNING: local Qwen is disabled; all sentiment scores are neutral.')
    section(log, 'FEATURE AND LABEL PREVIEW')
    log('Raw features before normalization; one labeled example per symbol per split.\nFeature windows end before the decision date. Label end is 20 trading sessions later.')
    preview = []
    for split_name, block in [('Train',tr),('Validation',va),('Test',te)]:
        for symbol in symbols:
            sample = next((r for r in block if r['symbol']==symbol), None)
            if sample:
                preview.append([split_name,symbol,str(sample['day']),str(sample['label_end'])]+
                               ['%.6f'%v for v in sample['x']]+['%.6f'%sample['y']])
    table(log,['Split','Symbol','Decision date','Label end']+FEATURES+['Forward return'],preview)
    early_stopping = settings.get('early_stopping', False)
    log('\nTraining: %d epochs PER MODEL; two ANN runs for the sentiment comparison.\nEarly stopping: %s' % (epochs, 'enabled (patience 10; restore best validation weights)' if early_stopping else 'disabled (run every requested epoch; retain final weights)'))
    models = fit_ann_pair(tr, va, hidden, lr, epochs, early_stopping, curve)
    for enabled, model in enumerate(models):
        mean, scale = model['mean'], model['scale']
        tx = np.array([r['x'] for r in tr])
        if enabled == 0:
            tx[:, 6] = 0
        tx = (tx - mean) / scale
        name = 'ANN + sentiment' if enabled else 'ANN zero sentiment'
        section(log, name.upper()+' — NORMALIZATION AND TRAINING')
        log('Statistics fitted on training rows only; reused for validation and test.')
        table(log, ['Feature', 'Training mean', 'Scale std', 'Normalized mean'],
              [[feature, '%.8f'%m, '%.8f'%s, '%.8f'%z] for feature,m,s,z in zip(FEATURES,mean,scale,tx.mean(axis=0))])
        net = model['net']
        log('\n%s: completed %d/%d epochs (%s).\nBest validation epoch: %d. Using %s weights.' % (name,net.epochs_completed,epochs,net.stop_reason,net.best_epoch,'best validation' if early_stopping else 'final epoch'))
    y = np.array([r['y'] for r in tr])
    vy = np.array([r['y'] for r in va])
    ey = np.array([r['y'] for r in te])
    test_predictions = []
    for enabled, model in enumerate(models):
        test_x = np.array([r['x'] for r in te])
        if enabled == 0:
            test_x[:, 6] = 0
        test_x = (test_x - model['mean']) / model['scale']
        test_predictions.append(model['net'].predict(test_x))
    weight = tune_sentiment_weight(models[0]['validation_prediction'],
                                   np.array([r['x'][6] for r in va]), vy, weight_limit)
    forest = Forest(int(settings.get('trees',100)),int(settings.get('depth',8)))
    forest.fit(np.array([r['x'][:6] for r in tr]), y>0)
    forest_pred = forest.predict(np.array([r['x'][:6] for r in te]))
    baseline = bool(np.mean(y>0)>=.5)
    test_sentiments = np.array([r['x'][6] for r in te])
    overlay_prediction = test_predictions[0] + weight * test_sentiments
    section(log,'MODEL COMPARISON')
    comparison = [['Majority-class baseline', '%.3f%%' % (100*np.mean((ey>0)==baseline)), 'N/A'],
                  ['A2 forest (Python translation)', '%.3f%%' % (100*np.mean(forest_pred==(ey>0))), 'N/A (classifier)']]
    log('A2 forest train accuracy: %.3f%% | training-majority baseline train: %.3f%%' % (100*np.mean(forest.predict(np.array([r['x'][:6] for r in tr]))==(y>0)),100*np.mean((y>0)==baseline)))
    for name,pred in [('ANN zero sentiment',test_predictions[0])]:
        comparison.append([name, '%.3f%%'%(100*np.mean((pred>0)==(ey>0))), '%.6f'%np.mean((pred-ey)**2)])
    if train_has_sentiment_signal:
        pred = test_predictions[1]
        comparison.append(['ANN with sentiment feature',
                           '%.3f%%'%(100*np.mean((pred>0)==(ey>0))),
                           '%.6f'%np.mean((pred-ey)**2)])
    else:
        comparison.append(['ANN with sentiment feature', 'N/A', 'N/A (no train variation)'])
    comparison.append(['ANN + validation-tuned sentiment overlay',
                       '%.3f%%'%(100*np.mean((overlay_prediction>0)==(ey>0))),
                       '%.6f'%np.mean((overlay_prediction-ey)**2)])
    table(log,['Model','Direction accuracy','Return MSE'],comparison)
    if train_has_sentiment_signal:
        log('Sentiment feature ablation max prediction difference: %.8f' %
            np.max(np.abs(test_predictions[0]-test_predictions[1])))
    else:
        log('Sentiment feature ablation is not measurable: the training sentiment feature was constant.')
    log('Sentiment overlay weight selected on validation: %.4f (search range: -%.4f to +%.4f).' %
        (weight,weight_limit,weight_limit))
    test_top_pick_returns = {
        'ann': float(top_pick_return(te,test_predictions[0],count)),
        'overlay': float(top_pick_return(te,overlay_prediction,count)),
    }
    log('Test top-%d daily mean forward return (gross, no fees): ANN %.4f%% | overlay %.4f%%.' %
        (count,100*test_top_pick_returns['ann'],100*test_top_pick_returns['overlay']))
    fold_results, skipped_folds = walk_forward_splits(rows,train_end,val_end)
    section(log,'EXPANDING WALK-FORWARD EVALUATION')
    fold_zero_rows, fold_zero_preds, fold_overlay_preds = [], [], []
    fold_feature_rows, fold_feature_preds = [], []
    fold_weights = []
    for fold_number, fold_train_end, fold_val_end, fold_test_end, parts in fold_results:
        fold_train, fold_validation, fold_test = parts
        if fold_number == 1:
            fold_models = models
        else:
            log('Training fold %d through %s (validation through %s).' %
                (fold_number,fold_train_end,fold_val_end))
            fold_models = fit_ann_pair(fold_train,fold_validation,hidden,lr,epochs,
                                       early_stopping,lambda *args: None)
        fold_train_signal = sentiment_coverage(fold_train)['distinct'] > 1
        fold_y = np.array([r['y'] for r in fold_test])
        fold_zero = predict_ann(fold_models[0],fold_test,zero_sentiment=True)
        fold_feature = predict_ann(fold_models[1],fold_test,zero_sentiment=False)
        fold_validation_y = np.array([r['y'] for r in fold_validation])
        fold_weight = tune_sentiment_weight(
            fold_models[0]['validation_prediction'],
            np.array([r['x'][6] for r in fold_validation]),
            fold_validation_y,weight_limit)
        fold_values = np.array([r['x'][6] for r in fold_test])
        fold_overlay = fold_zero + fold_weight * fold_values
        train_coverage = sentiment_coverage(fold_train)
        val_coverage = sentiment_coverage(fold_validation)
        test_coverage = sentiment_coverage(fold_test)
        log('Fold %d | train %s | validation %s | test %s | tuned weight %.4f | %d test rows' %
            (fold_number,
             '%d/%d scored'%(train_coverage['scored'],train_coverage['rows']),
             '%d/%d scored'%(val_coverage['scored'],val_coverage['rows']),
             '%d/%d scored'%(test_coverage['scored'],test_coverage['rows']),
             fold_weight,len(fold_test)))
        fold_zero_rows.extend(fold_test)
        fold_zero_preds.extend(fold_zero)
        fold_overlay_preds.extend(fold_overlay)
        fold_weights.append(fold_weight)
        if fold_train_signal:
            fold_feature_rows.extend(fold_test)
            fold_feature_preds.extend(fold_feature)
        else:
            log('Fold %d sentiment-feature ANN excluded: no sentiment-score variation in training.' % fold_number)
    for warning in skipped_folds:
        log(warning)
    walk_forward_summary = None
    if fold_zero_rows:
        wf_actual = np.array([r['y'] for r in fold_zero_rows])
        wf_zero = np.array(fold_zero_preds)
        wf_overlay = np.array(fold_overlay_preds)
        zero_direction, zero_mse = regression_metrics(wf_actual,wf_zero)
        overlay_direction, overlay_mse = regression_metrics(wf_actual,wf_overlay)
        walk_forward_summary = {
            'rows': len(wf_actual),
            'folds': len(fold_weights),
            'ann': {
                'direction_accuracy': float(zero_direction),
                'return_mse': float(zero_mse),
                'mean_top_pick_return': float(top_pick_return(fold_zero_rows,wf_zero,count)),
            },
            'overlay': {
                'direction_accuracy': float(overlay_direction),
                'return_mse': float(overlay_mse),
                'mean_top_pick_return': float(top_pick_return(fold_zero_rows,wf_overlay,count)),
            },
            'sentiment_feature': None,
        }
        log('Combined out-of-sample rows: %d across %d expanding folds; fold weights: %s' %
            (len(wf_actual),len(fold_weights),', '.join('%.4f'%value for value in fold_weights)))
        log('Walk-forward ANN: direction %.3f%% | MSE %.6f | top-%d daily mean return %.4f%%' %
            (100*zero_direction,zero_mse,count,100*top_pick_return(fold_zero_rows,wf_zero,count)))
        log('Walk-forward ANN + tuned sentiment overlay: direction %.3f%% | MSE %.6f | top-%d daily mean return %.4f%%' %
            (100*overlay_direction,overlay_mse,count,100*top_pick_return(fold_zero_rows,wf_overlay,count)))
        if fold_feature_rows:
            wf_feature_actual = np.array([r['y'] for r in fold_feature_rows])
            wf_feature = np.array(fold_feature_preds)
            feature_direction,feature_mse = regression_metrics(wf_feature_actual,wf_feature)
            walk_forward_summary['sentiment_feature'] = {
                'rows': len(wf_feature_actual),
                'direction_accuracy': float(feature_direction),
                'return_mse': float(feature_mse),
                'mean_top_pick_return': float(top_pick_return(fold_feature_rows,wf_feature,count)),
            }
            log('Walk-forward ANN with learned sentiment feature (%d rows): direction %.3f%% | MSE %.6f | top-%d daily mean return %.4f%%' %
                (len(wf_feature_actual),100*feature_direction,feature_mse,count,
                 100*top_pick_return(fold_feature_rows,wf_feature,count)))
        else:
            log('No fold had enough training sentiment variation to evaluate the learned sentiment feature.')
    else:
        log('No valid walk-forward folds; choose earlier train/validation dates or a longer price history.')
    # Common date with a feature-ready row for every symbol, including latest unlabeled rows.
    common = set.intersection(*[{r['day'] for r in rows if r['symbol']==s} for s in symbols])
    if not common:
        raise ValueError('No common decision date for all symbols.')
    decision = max(common)
    candidates = [r for r in rows if r['day']==decision]
    latest_predictions = predict_ann(models[0],candidates,zero_sentiment=True)
    for row,prediction in zip(candidates,latest_predictions):
        row['pred'] = float(prediction)
        row['score'] = row['pred']+weight*row['x'][6]
    candidates.sort(key=lambda r:r['score'],reverse=True)
    section(log,'PREDICTIONS + SENTIMENT')
    log('Decision: %s; simulated execution at supplied adjusted close.\nFinal score = price-only ANN return + validation-tuned sentiment weight * sentiment (%.4f).\n' % (decision,weight))
    table(log,['Symbol','Expected return','Sentiment','Final score','Reason'],
          [[r['symbol'],'%.3f%%'%(r['pred']*100),'%.3f'%r['x'][6],'%.5f'%r['score'],r['reason']] for r in candidates])
    lookup = {r['symbol']:cents(r['price'])/100 for r in candidates}
    cash,fee=cents(cash)/100,cents(fee)/100
    target=allocate([r['symbol'] for r in candidates],current,lookup,cash,fee,count,sell_only,trade_quantities)
    trades,remaining = plan(current,target,lookup,cash,fee,sell_only,tolerance,lots=trade_quantities)
    achieved=dict(current)
    for t in trades:
        achieved[t['symbol']]=achieved.get(t['symbol'],0)+(t['shares'] if t['action']=='BUY' else -t['shares'])
    total_fee = sum(cents(t['fee']) for t in trades)/100
    section(log,'GOAL PORTFOLIO')
    table(log,['Symbol','Shares','Price','Position value'],
          [[s,q,'$%.4f'%lookup[s],'$%.2f'%(q*lookup[s])] for s,q in target.items()])
    log('\nPortfolio value: $%.2f | fees: $%.2f | cash left: $%.2f' % (sum(q*lookup[s] for s,q in achieved.items()),total_fee,remaining))
    log('Achieved holdings: '+json.dumps(achieved)+' | goal tolerance: %.2f%%'%tolerance)
    section(log,'TRADE PLAN')
    log('A1 A* planner translated to Python. Allowed trade quantities: %s; prices fixed in cents.\n' %
        ', '.join(str(quantity) for quantity in trade_quantities))
    table(log,['Action','Shares','Symbol','Price','Fee','Running cash'],
          [[t['action'],t['shares'],t['symbol'],'$%.4f'%t['price'],'$%.2f'%t['fee'],'$%.2f'%t['cash']] for t in trades])
    log('Total fee: $%.2f | %d legal quantity trades; A* minimizes trade count.' % (total_fee,len(trades)))
    facts = dict(decision=str(decision),holdings=current,target=target,achieved=achieved,tolerance=tolerance,sell_only=sorted(sell_only),trades=trades,total_fee=total_fee,remaining_cash=remaining,sentiment_weight=weight,
                 ranking=[dict(symbol=r['symbol'], predicted_return=r['pred'], sentiment=r['x'][6], score=r['score'], reason=r['reason']) for r in candidates])
    from explanation import explain
    explanation, prompt, explanation_audit = explain(facts,llm,caller)
    facts['explanation_audit'] = explanation_audit
    section(log,'EXPLANATION')
    log('Source: %s | Validation: %s\n' % (explanation_audit['mode'],explanation_audit['validation']))
    import textwrap
    log('\n'.join(textwrap.fill(paragraph,width=88) for paragraph in explanation.splitlines()))
    section(log,'RAW PROMPT (sent only with LLM enabled)')
    log(prompt)
    facts['dashboard'] = {
        'data': {
            'symbols': symbols,
            'price_rows': len(prices),
            'price_start': str(min(bar.day for bar in prices)),
            'price_end': str(max(bar.day for bar in prices)),
            'news_rows': len(news),
            'news_sampling': str(settings.get('news_sampling', 'uploaded/custom')),
        },
        'decision_date': str(decision),
        'sentiment_enabled': bool(llm),
        'sentiment_coverage': coverage_by_split,
        'model_comparison': [
            {'model': row[0], 'direction_accuracy': row[1], 'return_mse': row[2]}
            for row in comparison
        ],
        'test_top_pick_returns': test_top_pick_returns,
        'walk_forward': walk_forward_summary,
        'skipped_folds': skipped_folds,
        'ranking': facts['ranking'],
        'portfolio': {
            'target': target,
            'achieved': achieved,
            'trades': trades,
            'total_fee': total_fee,
            'remaining_cash': remaining,
            'tolerance': tolerance,
        },
        'explanation': explanation,
    }
    return facts

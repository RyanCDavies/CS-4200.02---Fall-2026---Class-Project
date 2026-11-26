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
            x = [c[-1]/c[-6]-1, c[-1]/c[-21]-1, c[-1]/ma50,
                 ma20/ma50, v[-1]/max(v.mean(), 1), np.std(c[-20:]/c[-21:-1]-1), 0.0]
            end = bars[i+20] if i+20 < len(bars) else None
            rows.append(dict(day=bars[i].day, symbol=symbol, price=bars[i].close,
                             x=x, y=end.close/bars[i].close-1 if end else None,
                             label_end=end.day if end else None))
    return sorted(rows, key=lambda r: (r['day'], r['symbol']))


def split(rows, train_end, val_end):
    if train_end >= val_end:
        raise ValueError('Training end must precede validation end.')
    # Purge every forward label crossing a boundary (20 actual symbol sessions).
    train = [r for r in rows if r['label_end'] and r['label_end'] <= train_end]
    val = [r for r in rows if r['day'] > train_end and r['label_end'] and r['label_end'] <= val_end]
    test = [r for r in rows if r['day'] > val_end and r['y'] is not None]
    if not all([train, val, test]):
        raise ValueError('Not enough history for 50-session features, 20-session labels and three purged splits.')
    return train, val, test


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


def plan(current, target, prices, cash, fee):
    """Minimum transaction count under fixed per-symbol fee, unlimited lot size."""
    trades = []
    for selling in [True, False]:
        # Proceeds first prevents a small sale's fee from blocking an otherwise legal plan.
        order = sorted(set(current)|set(target), key=lambda s: (target.get(s,0)-current.get(s,0))*prices[s])
        for symbol in order:
            delta = target.get(symbol, 0)-current.get(symbol, 0)
            if delta == 0 or (delta < 0) != selling:
                continue
            cash -= delta*prices[symbol]+fee
            if cash < -1e-7:
                raise ValueError('Insufficient cash for a legal trade sequence including fees.')
            trades.append(dict(action='SELL' if selling else 'BUY', symbol=symbol,
                               shares=abs(delta), price=prices[symbol], fee=fee, cash=cash))
    return trades, cash


def run(settings, llm, log, curve, caller, load_prices, load_news, parse_day):
    from sklearn.ensemble import RandomForestClassifier
    prices = load_prices('' if settings['prices']=='demo' else settings['prices'])
    if not prices:
        raise ValueError('Price file is empty.')
    symbols = sorted({b.symbol for b in prices})
    news = load_news('' if settings['news']=='demo' else settings['news'], symbols)
    rows = dataset(prices)
    tr, va, te = split(rows, parse_day(settings['train_end']), parse_day(settings['val_end']))
    hidden = [int(h.strip()) for h in settings['hidden'].split(',')]
    lr, epochs = float(settings['lr']), int(settings['epochs'])
    cash, fee, weight = float(settings['cash']), float(settings['fee']), float(settings['weight'])
    count = int(settings['picks'])
    if not hidden or any(h <= 0 or h > 512 for h in hidden) or not 0 < lr <= 1 or not 0 < epochs <= 10000 or not 0 < count <= len(symbols) or not all(math.isfinite(v) for v in [cash,fee,weight]) or cash < 0 or fee < 0:
        raise ValueError('Invalid network, cash, fee, weight or stock-count settings.')
    current = json.loads(settings.get('holdings','{}'))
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
    y, vy, ey = [np.array([r['y'] for r in block]) for block in [tr,va,te]]
    models = []
    early_stopping = settings.get('early_stopping', False)
    log('\nTraining: %d epochs PER MODEL; two ANN runs for the sentiment comparison.\nEarly stopping: %s' % (epochs, 'enabled (patience 10; restore best validation weights)' if early_stopping else 'disabled (run every requested epoch; retain final weights)'))
    for enabled in [False,True]:
        arrays = [np.array([r['x'] for r in block]) for block in [tr,va,te]]
        if not enabled:
            for a in arrays: a[:,6] = 0
        mu, sd = arrays[0].mean(axis=0), arrays[0].std(axis=0)
        sd[sd<1e-9] = 1
        tx,vx,ex = [(a-mu)/sd for a in arrays]
        name = 'ANN + sentiment' if enabled else 'ANN zero sentiment'
        section(log, name.upper()+' — NORMALIZATION AND TRAINING')
        log('Statistics fitted on training rows only; reused for validation and test.')
        table(log, ['Feature', 'Training mean', 'Scale std', 'Normalized mean'],
              [[feature, '%.8f'%m, '%.8f'%s, '%.8f'%z] for feature,m,s,z in zip(FEATURES,mu,sd,tx.mean(axis=0))])
        net = Network(hidden,lr,epochs,early_stopping=early_stopping)
        net.fit(tx,y,vx,vy,lambda ep,a,b: curve(name,ep,a,b))
        log('\n%s: completed %d/%d epochs (%s).\nBest validation epoch: %d. Using %s weights.' % (name,net.epochs_completed,epochs,net.stop_reason,net.best_epoch,'best validation' if early_stopping else 'final epoch'))
        models.append((net,mu,sd,net.predict(ex)))
    forest = RandomForestClassifier(n_estimators=100,max_depth=6,min_samples_leaf=5,random_state=7,n_jobs=1)
    forest.fit(np.array([r['x'][:6] for r in tr]), y>0)
    forest_pred = forest.predict(np.array([r['x'][:6] for r in te]))
    baseline = bool(np.mean(y>0)>=.5)
    section(log,'MODEL COMPARISON')
    comparison = [['Majority-class baseline', '%.3f%%' % (100*np.mean((ey>0)==baseline)), 'N/A'],
                  ['Replacement random forest', '%.3f%%' % (100*np.mean(forest_pred==(ey>0))), 'N/A (classifier)']]
    for name,model in zip(['ANN zero sentiment','ANN + sentiment'],models):
        pred = model[3]
        comparison.append([name, '%.3f%%'%(100*np.mean((pred>0)==(ey>0))), '%.6f'%np.mean((pred-ey)**2)])
    table(log,['Model','Direction accuracy','Return MSE'],comparison)
    log('Sentiment ablation max prediction difference: %.8f' % np.max(np.abs(models[0][3]-models[1][3])))
    if not any(r['x'][6] for r in tr+va+te):
        log('All historical sentiment is zero: this run cannot establish an LLM benefit.')
    # Common date with a feature-ready row for every symbol, including latest unlabeled rows.
    common = set.intersection(*[{r['day'] for r in rows if r['symbol']==s} for s in symbols])
    if not common:
        raise ValueError('No common decision date for all symbols.')
    decision = max(common)
    candidates = [r for r in rows if r['day']==decision]
    net,mu,sd,_ = models[1]
    for r in candidates:
        r['pred'] = float(net.predict((np.array([r['x']])-mu)/sd)[0])
        r['score'] = r['pred']+weight*r['x'][6]
    candidates.sort(key=lambda r:r['score'],reverse=True)
    section(log,'PREDICTIONS + SENTIMENT')
    log('Decision: %s; simulated execution at supplied adjusted close.\nFinal score = predicted return + sentiment weight * sentiment.\n' % decision)
    table(log,['Symbol','Expected return','Sentiment','Final score','Reason'],
          [[r['symbol'],'%.3f%%'%(r['pred']*100),'%.3f'%r['x'][6],'%.5f'%r['score'],r['reason']] for r in candidates])
    lookup = {r['symbol']:r['price'] for r in candidates}
    budget = cash+sum(q*lookup[s] for s,q in current.items())
    picks = candidates[:count]
    # Reserve an upper bound: one fee per possibly changed symbol.
    reserve = fee*len(set(current)|{r['symbol'] for r in picks})
    per_stock = max(0,budget-reserve)/len(picks)
    target = {r['symbol']:int(per_stock//r['price']) for r in picks}
    trades,remaining = plan(current,target,lookup,cash,fee)
    total_fee = sum(t['fee'] for t in trades)
    section(log,'GOAL PORTFOLIO')
    table(log,['Symbol','Shares','Price','Position value'],
          [[s,q,'$%.4f'%lookup[s],'$%.2f'%(q*lookup[s])] for s,q in target.items()])
    log('\nPortfolio value: $%.2f | fees: $%.2f | cash left: $%.2f' % (sum(q*lookup[s] for s,q in target.items()),total_fee,remaining))
    section(log,'TRADE PLAN')
    log('Replacement fixed-fee planner (original A1 source not supplied).\n')
    table(log,['Action','Shares','Symbol','Price','Fee','Running cash'],
          [[t['action'],t['shares'],t['symbol'],'$%.4f'%t['price'],'$%.2f'%t['fee'],'$%.2f'%t['cash']] for t in trades])
    log('Total fee: $%.2f. One trade per changed symbol is minimal under this fixed-fee model.' % total_fee)
    facts = dict(decision=str(decision),holdings=current,target=target,trades=trades,total_fee=total_fee,remaining_cash=remaining,
                 ranking=[dict(symbol=r['symbol'], predicted_return=r['pred'], sentiment=r['x'][6], score=r['score'], reason=r['reason']) for r in candidates])
    prompt = 'Return JSON {"explanation":"one paragraph"}.\nExplain this simulated plan using only these supplied facts.\nDo not calculate, add numbers or promise returns.\n\n'+json.dumps(facts,indent=2)
    explanation = 'The simulation uses %d trades with $%.2f in fees and leaves $%.2f cash. Holdings move to the highest-ranked stocks using whole shares and a fee reserve.' % (len(trades),total_fee,remaining)
    if llm:
        try:
            answer = caller(prompt)['explanation']
            if not isinstance(answer,str) or not answer.strip(): raise ValueError('Empty explanation')
            explanation = answer
        except Exception as exc:
            explanation = 'Offline template (%s): %s' % (exc,explanation)
    section(log,'EXPLANATION')
    import textwrap
    log('\n'.join(textwrap.fill(paragraph,width=88) for paragraph in explanation.splitlines()))
    section(log,'RAW PROMPT (sent only with LLM enabled)')
    log(prompt)
    return facts

"""Python translation of submitted A1 planner.js: quantity-based A* in integer cents."""
import heapq
import math
from collections import deque
from decimal import Decimal, ROUND_HALF_UP

LOTS = (100,10,1)

def normalize_lots(lots):
    try:
        values = tuple(lots)
    except TypeError as exc:
        raise ValueError('Trade quantities must be positive whole numbers.') from exc
    if not values or any(type(value) is not int or value <= 0 for value in values):
        raise ValueError('Trade quantities must be positive whole numbers.')
    return tuple(sorted(set(values), reverse=True))

def cents(value):
    number = Decimal(str(value))
    if not number.is_finite() or number < 0:
        raise ValueError('Money must be finite and nonnegative.')
    return int((number*100).quantize(Decimal('1'),rounding=ROUND_HALF_UP))

def lot_count(q, lots=LOTS):
    lots = normalize_lots(lots)
    if type(q) is not int or q < 0:
        raise ValueError('Share quantities must be nonnegative whole numbers.')
    counts = [None] * (q + 1)
    counts[0] = 0
    for quantity in range(1, q + 1):
        options = [counts[quantity - lot] + 1 for lot in lots
                   if lot <= quantity and counts[quantity - lot] is not None]
        if options:
            counts[quantity] = min(options)
    return counts[q]

def plan(current,target,prices,cash,fee,sell_only=(),tolerance=0,max_states=300000,lots=LOTS):
    lots = normalize_lots(lots)
    symbols = sorted(set(current)|set(target))
    if not math.isfinite(tolerance) or not 0<=tolerance<=100:
        raise ValueError('Tolerance must be 0–100 percent.')
    if any(type(q) is not int or q<0 for q in list(current.values())+list(target.values())):
        raise ValueError('Holdings and goals must be nonnegative whole shares.')
    prices_c = [cents(prices[s]) for s in symbols]
    if any(p<=0 for p in prices_c): raise ValueError('Prices must round to positive cents.')
    start = tuple(current.get(s,0) for s in symbols)
    low = [math.ceil(target.get(s,0)*(1-tolerance/100)) for s in symbols]
    high = [math.floor(target.get(s,0)*(1+tolerance/100)) for s in symbols]
    maximum = [max(q,h)+2*max(lots) for q,h in zip(start,high)]
    if any(limit > max_states for limit in maximum):
        raise ValueError('Configured trade quantities create too large a search range; reduce quantities or goals.')
    if any(s in sell_only and low[i]>start[i] for i,s in enumerate(symbols)):
        raise ValueError('Sell-only goal requires buying shares.')
    # Stronger admissible heuristic than A1's ceil(distance/100): shortest lot
    # distance per stock ignoring cash. Sum remains a lower bound on trade count.
    distances=[]
    for i,s in enumerate(symbols):
        dist={q:0 for q in range(low[i],high[i]+1)}; todo=deque(dist)
        while todo:
            q=todo.popleft()
            for lot in lots:
                for prev in ([q+lot] if s in sell_only else [q+lot,q-lot]):
                    if 0<=prev<=maximum[i] and prev not in dist:
                        dist[prev]=dist[q]+1; todo.append(prev)
        distances.append(dist)
    def heuristic(q): return sum(d.get(v,math.inf) for d,v in zip(distances,q))
    cash_c,fee_c=cents(cash),cents(fee)
    # Immutable node links avoid changing an ancestor during path reconstruction.
    nodes=[(start,cash_c,0,None,None)]
    best={start:0}; serial=0
    heap=[(heuristic(start),heuristic(start),-cash_c,serial,0)]
    explored=0
    while heap:
        *_,idx=heapq.heappop(heap)
        holdings,balance,g,parent,action=nodes[idx]
        if best.get(holdings)!=g: continue
        explored+=1
        if explored>max_states: raise ValueError('A* search limit reached; reduce picks/quantities or enable tolerance.')
        if all(l<=q<=h for q,l,h in zip(holdings,low,high)):
            trades=[]
            while nodes[idx][4] is not None:
                node=nodes[idx]; trades.append(dict(node[4],cash=node[1]/100)); idx=node[3]
            return list(reversed(trades)),balance/100
        for i,s in enumerate(symbols):
            for lot in lots:
                for sign in (1,-1):
                    if sign==1 and s in sell_only: continue
                    quantity=holdings[i]+sign*lot
                    new_cash=balance-sign*lot*prices_c[i]-fee_c
                    if not 0<=quantity<=maximum[i] or new_cash<0: continue
                    q=list(holdings); q[i]=quantity; q=tuple(q)
                    if best.get(q,math.inf)<=g+1: continue
                    best[q]=g+1; serial+=1
                    trade=dict(action='BUY' if sign==1 else 'SELL',symbol=s,shares=lot,price=prices_c[i]/100,fee=fee_c/100)
                    nodes.append((q,new_cash,g+1,idx,trade)); h=heuristic(q)
                    heapq.heappush(heap,(g+1+h,h,-new_cash,serial,len(nodes)-1))
    raise ValueError('No legal plan exists with these trade quantities, cash and sell-only constraints.')

def allocate(ranking,current,prices,cash,fee,count,sell_only=(),lots=LOTS):
    """A2 equal-dollar allocation with conservative liquidation + buy-lot fees."""
    lots = normalize_lots(lots)
    selected=[s for s in ranking if s not in sell_only][:count]
    if not selected: raise ValueError('No buy-eligible stocks to allocate.')
    fee_c=cents(fee); pc={s:cents(p) for s,p in prices.items()}
    budget=cents(cash)+sum(q*pc[s] for s,q in current.items())
    reserve=0
    for quantity in current.values():
        transactions = lot_count(quantity,lots)
        if transactions is None:
            transactions = lot_count(quantity,LOTS)
        reserve += transactions*fee_c
    allowance=max(0,budget-reserve)//len(selected)
    step=math.gcd(*lots)
    target={}
    for s in selected:
        if pc[s]<=0: raise ValueError('Price rounds to zero cents.')
        q=allowance//pc[s]
        current_quantity=current.get(s,0)
        residue=current_quantity%step
        q-=((q-residue)%step)
        if q<residue: q=residue
        while q>=residue:
            transactions=lot_count(abs(q-current_quantity),lots)
            if transactions is not None and q*pc[s]+transactions*fee_c<=allowance:
                break
            q-=step
        if q<residue: q=residue
        target[s]=q
    return target

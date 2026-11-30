"""Fail-closed explanation rendering: no unchecked model prose is displayed."""
import json
from collections import defaultdict
from decimal import Decimal


def money(value):
    return '$'+format(Decimal(str(value)).quantize(Decimal('0.01')), ',.2f')


def approved_explanations(facts):
    trades = facts['trades']
    totals = defaultdict(int)
    for trade in trades:
        if trade['action'] not in ('BUY','SELL'):
            raise ValueError('Unknown computed trade action')
        totals[(trade['action'],trade['symbol'])] += trade['shares']
    overview = ('This simulated plan contains %d trades.' % len(trades)
                if trades else 'This simulated plan requires no trades.')
    actions = ' '.join('%s %d shares of %s in total.' %
                       ('Buy' if action=='BUY' else 'Sell', quantity, symbol)
                       for (action,symbol),quantity in sorted(totals.items()))
    balances = 'Total fees are %s, leaving %s in cash.' % (money(facts['total_fee']),money(facts['remaining_cash']))
    positions = ', '.join('%s: %d shares'%(s,q) for s,q in sorted(facts['achieved'].items()) if q)
    holdings = 'Resulting holdings: '+(positions if positions else 'no shares')+'.'
    # Use achieved holdings rather than targets: tolerance and no-op plans can differ.
    concise = ' '.join(part for part in [overview,actions,balances] if part)
    detailed = concise+' '+holdings
    return [concise,detailed]


def explain(facts, enabled, caller):
    approved = approved_explanations(facts)
    prompt = ('Choose one of the approved explanations below and copy it verbatim. '
              'Return JSON with exactly one key: "explanation". Do not add, remove, '
              'paraphrase, or calculate anything. These describe a simulation, not executed orders.\n\n'
              +json.dumps({'computed_plan':facts,'approved_explanations':approved},indent=2))
    audit = dict(mode='template',validation='LLM disabled',raw_response=None)
    if not enabled:
        return approved[1],prompt,audit
    try:
        response = caller(prompt)
        audit['raw_response'] = response
        if not isinstance(response,dict) or set(response)!={'explanation'} or not isinstance(response['explanation'],str):
            raise ValueError('Expected JSON containing only an explanation string')
        normalized = ' '.join(response['explanation'].split())
        for candidate in approved:
            if normalized == ' '.join(candidate.split()):
                audit.update(mode='validated_qwen',validation='Matched code-generated plan facts')
                return candidate,prompt,audit
        raise ValueError('Explanation contains changed, missing, or unsupported claims')
    except Exception as exc:
        audit.update(mode='template_fallback',validation=str(exc))
        return approved[1],prompt,audit

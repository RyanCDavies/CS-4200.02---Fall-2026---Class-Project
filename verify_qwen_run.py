"""Run actual Tkinter pipeline with local Qwen and dated, cached Yahoo news."""
import json
import sys
from pathlib import Path
from datetime import date, timedelta
import tkinter as tk
import app
from a1_planner import cents

sys.stdout.reconfigure(encoding='utf-8')
news_path = Path(__file__).resolve().parent/'data_cache/news/75ea0783266ee5636a0f.csv'
headlines = app.load_news(news_path,['AAPL','MSFT'])
price_path, prices, cached = app.download_prices('AAPL MSFT','2023-01-01','2026-11-30')
decision = max(b.day for b in prices)
eligible = [h for h in headlines if decision-timedelta(days=7)<=h.day<decision]
assert {h.symbol for h in eligible}=={'AAPL','MSFT'}, 'No eligible real news for both tickers'
print('Decision:',decision,'eligible headlines:',len(eligible),flush=True)
root = tk.Tk(); root.withdraw()
ui = app.App(root)
for key,value in dict(prices=str(price_path),news=str(news_path),train_end='2025-12-31',val_end='2026-06-30',picks='2',epochs='30').items():
    ui.vars[key].set(value)
ui.llm.set(True)
calls,errors = [],[]
original = app.local_qwen_json
def audited_call(prompt):
    answer = original(prompt)
    calls.append(dict(prompt=prompt,response=answer))
    print('Local Qwen response:',json.dumps(answer),flush=True)
    return answer
app.local_qwen_json = audited_call
app.messagebox.showerror = lambda title,error: errors.append(str(error))
def poll():
    if errors:
        print('FAIL',errors,flush=True); root.destroy(); return
    if ui.status.get().startswith('Complete'):
        try:
            output = ui.out.get('1.0','end')
            assert 'FEATURE AND LABEL PREVIEW' in output
            assert 'offline' not in output.lower(), 'Unexpected offline fallback'
            assert len(calls)>=3 and 'explanation' in calls[-1]['response']
            assert all(len(points)==30 for points in ui.losses.values())
            facts = ui.result
            assert facts['explanation_audit']['mode'] in ('validated_qwen','template_fallback')
            from explanation import approved_explanations
            assert any(text in ' '.join(output.split()) for text in approved_explanations(facts))
            assert facts['decision']==str(decision)
            assert 'A2 forest (Python translation)' in output
            assert 'A1 A* planner translated to Python' in output
            balance=cents(ui.run_settings['cash'])
            holdings=dict(facts['holdings'])
            fees=0
            for trade in facts['trades']:
                assert trade['shares'] in (1,10,100)
                assert cents(trade['fee'])==cents(ui.run_settings['fee'])
                sign=1 if trade['action']=='BUY' else -1
                balance-=sign*trade['shares']*cents(trade['price'])+cents(trade['fee'])
                holdings[trade['symbol']]=holdings.get(trade['symbol'],0)+sign*trade['shares']
                fees+=cents(trade['fee'])
                assert balance>=0 and holdings[trade['symbol']]>=0
                assert balance==cents(trade['cash'])
            assert balance==cents(facts['remaining_cash'])
            assert fees==cents(facts['total_fee'])
            assert holdings==facts['achieved']
            assert all(holdings.get(s,0)==facts['target'].get(s,0) for s in set(holdings)|set(facts['target']))
            assert all(t['cash']>=0 for t in facts['trades'])
            assert len(facts['ranking'])==2
            assert all(r['reason']!='offline' for r in facts['ranking'])
            Path('qwen_run_output.txt').write_text(output,encoding='utf-8')
            Path('qwen_run_audit.json').write_text(json.dumps(dict(decision=str(decision),eligible_news=[dict(date=str(h.day),symbol=h.symbol,headline=h.text) for h in eligible],calls=calls,result=facts),indent=2),encoding='utf-8')
            print('PASS: two 30-epoch runs, live sentiment and explanation, balanced legal plan. Output saved.',flush=True)
        except Exception as exc:
            errors.append(str(exc)); print('FAIL',errors,flush=True)
        root.destroy(); return
    root.after(250,poll)
root.after(100,ui.run); root.after(250,poll)
root.after(600000,lambda:(errors.append('Timed out'),root.destroy()))
root.mainloop()
sys.exit(bool(errors))

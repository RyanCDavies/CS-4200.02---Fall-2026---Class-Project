"""Exercise the actual Tkinter download and pipeline callbacks with real data."""
import sys
import re
from pathlib import Path
import tkinter as tk
import app

sys.stdout.reconfigure(encoding='utf-8')

root = tk.Tk()
root.withdraw()
ui = app.App(root)
ui.vars['start'].set('2023-01-01')
ui.vars['end'].set('2025-01-01')
ui.vars['train_end'].set('2023-12-31')
ui.vars['val_end'].set('2024-06-30')
errors = []
app.messagebox.showerror = lambda title, error: errors.append(str(error))
stage = 'download'

def poll():
    global stage
    status = ui.status.get()
    if errors:
        print('FAIL:', errors, flush=True)
        root.destroy()
        return
    if stage == 'download' and status.startswith(('Downloaded:', 'Cache loaded:')):
        print(status, flush=True)
        stage = 'pipeline'
        ui.run()
    elif stage == 'pipeline' and status.startswith('Complete'):
        output = ui.out.get('1.0', 'end')
        assert len(ui.losses)==2
        for points in ui.losses.values():
            assert [p[0] for p in points]==list(range(1,int(ui.vars['epochs'].get())+1))
        assert output.count('  Epoch ')==2*int(ui.vars['epochs'].get())
        assert '\n\n'+'='*88+'\nGOAL PORTFOLIO\n' in output
        assert ui.out.cget('wrap')=='none'
        for section in ['MODEL COMPARISON', 'PREDICTIONS + SENTIMENT', 'GOAL PORTFOLIO', 'TRADE PLAN', 'EXPLANATION']:
            assert section in output, section
        used, fees, left = map(float, re.search(r'Portfolio value: \$(\d+\.\d+) \| fees: \$(\d+\.\d+) \| cash left: \$(\d+\.\d+)', output).groups())
        assert left >= 0 and abs(used + fees + left - 10000) < .02
        assert not re.search(r'\b(nan|inf)\b', output, re.I)
        Path('real_run_output.txt').write_text(output, encoding='utf-8')
        print(output, flush=True)
        root.destroy()
        return
    root.after(500, poll)

root.after(100, ui.download)
root.after(500, poll)
root.after(240000, lambda: (errors.append('Timed out'), root.destroy()))
root.mainloop()
sys.exit(bool(errors))

"""StrokePerturb repeated-target desktop application."""
import argparse
import csv
import json
import math
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

from strokeperturb.target_reliability import fit, predict
from strokeperturb.ontarget import _read_csv

SCALE = 'mean-log1p-CP10K'

def fit_file(training, model):
    rows = _read_csv(Path(training), ['mouse', 'target', 'x', 'y'])
    result = fit(*([r[k] for r in rows] for k in ('x','y','target','mouse')),scale=SCALE)
    with Path(model).open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    return f"Model saved. {len(result['mice'])} training mice, {result['repeated_targets']} repeated targets."

def predict_file(model, queries, output):
    model_data=json.loads(Path(model).read_text(encoding='utf-8'))
    rows=_read_csv(Path(queries), ['mouse','target','x'])
    if {'y','predicted_change','support_mice'}.intersection(rows[0]):
        raise ValueError('Queries must contain only inputs, without response or prediction columns.')
    if len(set((r['mouse'],r['target']) for r in rows)) != len(rows):
        raise ValueError('Duplicate mouse–target rows in the query file.')
    values=predict(model_data,*([r[k] for r in rows] for k in ('x','target','mouse')),scale=SCALE)
    with Path(output).open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['mouse','target','x','support_mice','predicted_change'])
        writer.writeheader()
        for r,v in zip(rows,values):
            writer.writerow(dict(mouse=r['mouse'],target=r['target'],x=r['x'],
                  support_mice=int(model_data['supports'][r['target']][0]),predicted_change=float(v)))
    return f"Saved {len(rows)} predictions."

def main():
    root=tk.Tk()
    root.title('StrokePerturb — target response')
    root.geometry('760x500')
    outer=ttk.Frame(root,padding=18);outer.pack(fill='both',expand=True)
    ttk.Label(outer,text='StrokePerturb',font=('Segoe UI',20,'bold')).pack(anchor='w')
    ttk.Label(outer,text='Known-target gene response in a new mouse',font=('Segoe UI',12)).pack(anchor='w',pady=(0,9))
    info=('Use measured responses for at least two training mice per target. Input x is mean log1p(CP10K) '
          'expression in matched NTC0 nuclei. Training y is treated minus disjoint NTC1 expression. '
          'The output predicts the targeted gene itself. Query mice must be absent from training.')
    ttk.Label(outer,text=info,wraplength=710,justify='left').pack(anchor='w',pady=(0,12))
    tabs=ttk.Notebook(outer);tabs.pack(fill='both',expand=True)
    status=tk.StringVar(value='Select files to begin.')
    def tab(title,fields,button,call):
        pane=ttk.Frame(tabs,padding=15);tabs.add(pane,text=title); entries={}
        for i,(label,mode,ext) in enumerate(fields):
            ttk.Label(pane,text=label).grid(row=i,column=0,sticky='w',pady=8)
            var=tk.StringVar();entries[label]=var
            ttk.Entry(pane,textvariable=var,width=56).grid(row=i,column=1,padx=8)
            def choose(v=var,m=mode,e=ext):
                x=(filedialog.asksaveasfilename(defaultextension=e,filetypes=[(e.upper()[1:]+' files','*'+e)]) if m=='save'
                   else filedialog.askopenfilename(filetypes=[(e.upper()[1:]+' files','*'+e)]))
                if x:v.set(x)
            ttk.Button(pane,text='Browse',command=choose).grid(row=i,column=2)
        def action():
            try:
                paths=[entries[label].get().strip() for label,_,_ in fields]
                if not all(paths):raise ValueError('Select every input and output file.')
                result=call(*paths);status.set(result);messagebox.showinfo('StrokePerturb',result)
            except Exception as ex:
                status.set('Could not complete the operation.');messagebox.showerror('StrokePerturb',str(ex))
        ttk.Button(pane,text=button,command=action).grid(row=len(fields),column=1,sticky='w',padx=8,pady=16)
    tab('Train',[('Training CSV','open','.csv'),('New model JSON','save','.json')],'Train model',fit_file)
    tab('Predict',[('Model JSON','open','.json'),('Query CSV','open','.csv'),('New output CSV','save','.csv')],'Predict',predict_file)
    ttk.Label(outer,textvariable=status,wraplength=710).pack(anchor='w',pady=8)
    root.mainloop()

def cli():
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest='action')
    f=sub.add_parser('fit');f.add_argument('training');f.add_argument('model')
    p=sub.add_parser('predict');p.add_argument('model');p.add_argument('queries');p.add_argument('output')
    args=ap.parse_args()
    if args.action=='fit':fit_file(args.training,args.model)
    elif args.action=='predict':predict_file(args.model,args.queries,args.output)
    else:main()

if __name__=='__main__':
    cli()

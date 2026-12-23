"""StrokePerturb desktop application and command-line interface."""
import argparse
import csv
import json
import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from strokeperturb.target_reliability import fit, predict
from strokeperturb.ontarget import _read_csv

SCALE = 'mean-log1p-CP10K'
EXAMPLES = {
    'synthetic_training.csv': 'mouse,target,x,y\nm1,A,1.0,-0.4\nm2,A,1.2,-0.5\nm1,B,2.0,-0.8\nm2,B,2.2,-0.9\n',
    'synthetic_queries.csv': 'mouse,target,x\nm3,A,1.1\nm3,B,2.1\n',
}

def fit_file(training, model):
    rows = _read_csv(Path(training), ['mouse', 'target', 'x', 'y'])
    result = fit(*([r[k] for r in rows] for k in ('x','y','target','mouse')), scale=SCALE)
    with Path(model).open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return f"{len(result['mice'])} training mice; {result['repeated_targets']} repeated targets. Model saved."

def predict_file(model, queries, output):
    data = json.loads(Path(model).read_text(encoding='utf-8'))
    rows = _read_csv(Path(queries), ['mouse','target','x'])
    if {'y','predicted_change','support_mice'}.intersection(rows[0]):
        raise ValueError('Query CSV must contain inputs only (mouse,target,x).')
    if len(set((r['mouse'],r['target']) for r in rows)) != len(rows):
        raise ValueError('Duplicate mouse–target rows in query CSV.')
    values = predict(data, *([r[k] for r in rows] for k in ('x','target','mouse')), scale=SCALE)
    with Path(output).open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['mouse','target','x','support_mice','predicted_change'])
        writer.writeheader()
        for r, v in zip(rows, values):
            writer.writerow(dict(mouse=r['mouse'], target=r['target'], x=r['x'],
                support_mice=int(data['supports'][r['target']][0]), predicted_change=float(v)))
    return f"{len(rows)} predictions saved."

def export_examples(folder):
    folder = Path(folder)
    for name in EXAMPLES:
        if (folder / name).exists():
            raise FileExistsError(f'{name} already exists. Choose an empty folder.')
    for name, content in EXAMPLES.items():
        with (folder / name).open('x', encoding='utf-8', newline='') as f:
            f.write(content)

def main():
    root = tk.Tk()
    root.title('StrokePerturb | Response Studio')
    root.geometry('900x650')
    root.minsize(760, 560)
    root.configure(bg='#eef3f5')
    style = ttk.Style(root)
    if 'clam' in style.theme_names():
        style.theme_use('clam')
    style.configure('TFrame', background='#ffffff')
    style.configure('TLabel', background='#ffffff', foreground='#203747', font=('Segoe UI', 10))
    style.configure('Title.TLabel', font=('Segoe UI', 23, 'bold'), foreground='#12384c')
    style.configure('Sub.TLabel', font=('Segoe UI', 11), foreground='#386477')
    style.configure('Muted.TLabel', foreground='#516876')
    style.configure('TButton', padding=(12, 7), font=('Segoe UI', 10))
    style.configure('Action.TButton', background='#176e78', foreground='white', padding=(16, 9))
    style.map('Action.TButton', background=[('active','#115760')], foreground=[('active','white')])
    style.configure('TNotebook.Tab', padding=(18, 9), font=('Segoe UI', 10))
    outer = ttk.Frame(root, padding=22)
    outer.pack(fill='both', expand=True, padx=12, pady=12)
    ttk.Label(outer, text='StrokePerturb', style='Title.TLabel').pack(anchor='w')
    ttk.Label(outer, text='已测靶点跨动物响应预测  ·  Known-target response prediction', style='Sub.TLabel').pack(anchor='w', pady=(0,14))
    tabs = ttk.Notebook(outer)
    tabs.pack(fill='both', expand=True)
    guide = ttk.Frame(tabs, padding=18)
    tabs.add(guide, text='使用指南 / Guide')
    ttk.Label(guide, text='快速开始 / Quick start', style='Sub.TLabel').pack(anchor='w', pady=(0,8))
    instructions = (
        '1  导出合成示例，或准备自己的 UTF-8 CSV。\n'
        '    Export the synthetic examples or prepare UTF-8 CSV files.\n\n'
        '2  训练 / Train：mouse,target,x,y。x 为 NTC0 核的目标基因平均表达；\n'
        '    y 为处理组减去独立 NTC1 核的平均表达。均使用逐核 log1p(CP10K)。\n\n'
        '3  预测 / Predict：mouse,target,x。查询动物须与训练动物独立，\n'
        '    每个靶点至少有两只训练动物。输出 predicted_change 和 support_mice。\n\n'
        'Use matched brain region, cell subclass, assay and controls throughout.\n'
        'Predictions concern the targeted gene itself; new targets are unsupported.\n'
        'Use a new output filename. Keep animal IDs and model files secure.'
    )
    ttk.Label(guide, text=instructions, justify='left', wraplength=790).pack(anchor='w')
    def export():
        folder = filedialog.askdirectory(title='选择空目录 / Select an empty folder')
        if not folder:
            return
        try:
            export_examples(folder)
            status.set('合成示例已导出 / Synthetic examples exported.')
            messagebox.showinfo('StrokePerturb', '示例已导出 / Examples exported.')
        except Exception as exc:
            report_error(exc)
    ttk.Button(guide, text='导出示例 / Export examples', command=export).pack(anchor='w', pady=12)
    status = tk.StringVar(value='就绪 / Ready')
    last_folder = [None]
    def report_error(exc):
        msg = str(exc)
        if isinstance(exc, FileExistsError):
            msg = '输出文件已存在，请选择新文件名。 / Output exists. Choose a new filename.\n' + msg
        status.set('操作失败 / Operation failed')
        messagebox.showerror('StrokePerturb', msg)
    def add_tab(title, description, fields, button, call):
        pane = ttk.Frame(tabs, padding=18)
        tabs.add(pane, text=title)
        ttk.Label(pane, text=description, wraplength=760, justify='left', style='Muted.TLabel').grid(
            row=0, column=0, columnspan=3, sticky='w', pady=(0,15))
        pane.columnconfigure(1, weight=1)
        entries = []
        for i,(label,mode,ext) in enumerate(fields, 1):
            ttk.Label(pane, text=label).grid(row=i,column=0,sticky='w',pady=8)
            var = tk.StringVar()
            entries.append(var)
            ttk.Entry(pane, textvariable=var).grid(row=i,column=1,sticky='ew',padx=9)
            def browse(v=var,m=mode,e=ext):
                opts = dict(filetypes=[(e[1:].upper()+' files','*'+e)])
                if m == 'save':
                    p = filedialog.asksaveasfilename(defaultextension=e, confirmoverwrite=False, **opts)
                else:
                    p = filedialog.askopenfilename(**opts)
                if p:
                    v.set(p)
            ttk.Button(pane,text='浏览 / Browse',command=browse).grid(row=i,column=2)
        def action():
            try:
                paths = [v.get().strip() for v in entries]
                if not all(paths):
                    raise ValueError('请选择所有文件 / Select all files.')
                result = call(*paths)
                last_folder[0] = str(Path(paths[-1]).resolve().parent)
                status.set(result)
                messagebox.showinfo('StrokePerturb', result)
            except Exception as exc:
                report_error(exc)
        ttk.Button(pane,text=button,style='Action.TButton',command=action).grid(
            row=len(fields)+1,column=1,sticky='w',padx=9,pady=18)
    add_tab('训练 / Train', '选择训练 CSV 和新的模型文件。 / Select training CSV and a new model JSON.',
        [('训练 CSV','open','.csv'),('模型 JSON','save','.json')], '训练模型 / Train', fit_file)
    add_tab('预测 / Predict', '选择模型、查询 CSV 和新的输出文件。 / Select model, query CSV and new output CSV.',
        [('模型 JSON','open','.json'),('查询 CSV','open','.csv'),('输出 CSV','save','.csv')],
        '生成预测 / Predict', predict_file)
    footer = ttk.Frame(outer)
    footer.pack(fill='x', pady=(12,0))
    ttk.Label(footer, textvariable=status, style='Muted.TLabel').pack(side='left')
    def open_folder():
        if last_folder[0] and os.name == 'nt':
            os.startfile(last_folder[0])
    ttk.Button(footer,text='打开输出目录 / Open folder',command=open_folder).pack(side='right')
    root.mainloop()

def cli():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='action')
    f = sub.add_parser('fit'); f.add_argument('training'); f.add_argument('model')
    p = sub.add_parser('predict'); p.add_argument('model'); p.add_argument('queries'); p.add_argument('output')
    args = ap.parse_args()
    if args.action == 'fit':
        print(fit_file(args.training,args.model))
    elif args.action == 'predict':
        print(predict_file(args.model,args.queries,args.output))
    else:
        main()

if __name__ == '__main__':
    cli()

"""Offline, self-refreshing fold dashboard and machine-readable progress."""
import csv
from datetime import datetime
from html import escape
from io import StringIO
import json
import os

from .io import write_json


def atomic_text(path, content):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(content, encoding='utf-8')
    os.replace(tmp, path)


def series(out, stage, history):
    write_json(out / f'{stage}_history.json', history)
    rows = [dict(epoch=item['epoch'] + 1, lr=item['lr'], train_loss=item['loss'],
                 **{'val_' + k: v for k, v in item['validation'].items()}) for item in history]
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[-1]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(out / f'{stage}.csv', stream.getvalue())


def fmt(v):
    if v is None:
        return '—'
    if isinstance(v, float):
        return f'{v:.5g}'
    return escape(str(v))


def table(rows):
    keys = list(rows[0])
    return ('<div class="scroll"><table><thead><tr>'
            + ''.join(f'<th>{escape(k)}</th>' for k in keys)
            + '</tr></thead><tbody>'
            + ''.join('<tr>' + ''.join(f'<td>{fmt(r.get(k))}</td>' for k in keys)
                      + '</tr>' for r in rows)
            + '</tbody></table></div>')


def chart(rows, names):
    colors = ['#017672', '#b95018', '#4a52b9', '#932d71']
    values = [r[k] for r in rows for k in names if r[k] is not None]
    if not values:
        return ''
    low, high = min(values), max(values)
    labels, lines = [], []
    for name, color in zip(names, colors):
        labels.append(f'<b style="color:{color}">{name}</b>')
        points = []
        for i, row in enumerate(rows):
            if row[name] is None:
                continue
            x = 65 + 620 * i / max(len(rows)-1, 1)
            y = 145 - 125 * (row[name]-low) / max(high-low, 1e-12)
            points.append(f'{x:.2f},{y:.2f}')
            lines.append(f'<circle cx="{x}" cy="{y}" r="2.3" fill="{color}"><title>'
                         f'Epoch {i+1} · {name} {fmt(row[name])}</title></circle>')
        lines.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')
    return ('<figure>' + '　'.join(labels) + '<svg viewBox="0 0 700 180">'
            '<path d="M65 20 H685 M65 145 H685" stroke="#dce3ea"/>'
            f'<text x="0" y="25">{high:.3g}</text><text x="0" y="148">{low:.3g}</text>'
            f'<text x="63" y="170">Epoch 1</text><text x="605" y="170">Epoch {len(rows)}</text>'
            + ''.join(lines) + '</svg></figure>')


STYLE = """
body{background:#f3f6f8;color:#183247;max-width:1190px;margin:3% auto;padding:0 2%;font:15px/1.55 system-ui}
article,header,figure{background:white;padding:18px;border-radius:12px;margin:14px 0}
h1,h2,p{margin:5px 0}header{border-left:6px solid #017672}
progress{accent-color:#017672;width:100%}.scroll{overflow:auto;max-height:350px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;padding:8px;border-bottom:1px solid #e2eaf0}
th{background:#e8eff4;position:sticky;top:0}tr:hover{background:#eef9f8}
svg{display:block;width:100%;font-size:13px}.plots{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(435px,100%),1fr))}
a{color:#016763}
"""


class Dashboard:
    def __init__(self, out, config):
        self.out = out
        self.c = config

    def update(self, stage, done=0, total=0, epoch=None, losses=None, state='running'):
        if done not in (0, 1, total) and done % 10:
            return
        loss = sum(losses)/len(losses) if losses else None
        now = datetime.now().astimezone().isoformat(timespec='seconds')
        write_json(self.out/'progress.json', dict(updated=now, stage=stage, state=state,
                   epoch=epoch, done=done, total=total, running_mean_loss=loss))
        refresh = '<meta http-equiv="refresh" content="30">' if state == 'running' else ''
        c = self.c
        parts = [f'<!doctype html><html lang="zh"><meta charset="utf-8">{refresh}',
                 '<meta name="viewport" content="width=device-width,initial-scale=1">',
                 f'<title>ShapNet · {self.out.name}</title><style>{STYLE}</style><body>',
                 f'<header><h1>ShapNet · {self.out.name}</h1>',
                 f'<p>{escape(c["mil"]["name"])} · {escape(c.get("importance_method","gradient"))} · '
                 f'{escape(c["student"]["kind"])} · {escape(c.get("student_loss","mse"))}</p>',
                 f'<h2>{escape(stage)} · {state}</h2>']
        if epoch:
            parts.append(f'Epoch {epoch}　')
        if total:
            parts.append(f'WSI {done} / {total}<progress value="{done}" max="{total}"></progress>')
        if loss is not None:
            parts.append(f'本轮已处理切片的平均损失 {fmt(loss)}')
        parts.append(f'<p>更新于 {now} · 运行期间每 30 秒刷新</p></header>')
        result = self.out/'metrics.json'
        if result.exists():
            parts.append('<article><h2>测试集分类结果</h2>' + table([
                dict(mode=k, **v) for k, v in json.loads(result.read_text()).items()]) + '</article>')
        for name, title, criterion in [('teacher','教师','auc'), ('student','学生','spearman')]:
            history = self.out/f'{name}_history.json'
            if not history.exists():
                continue
            data = json.loads(history.read_text())
            rows = [dict(epoch=r['epoch']+1, lr=r['lr'], train_loss=r['loss'],
                         val_loss=r['validation'].get('loss'),
                         **{k:v for k,v in r['validation'].items() if k != 'loss' and not k.endswith('_valid_bags')})
                    for r in data]
            valid = [r for r in rows if r.get(criterion) is not None]
            best = max(valid, key=lambda r:r[criterion]) if valid else None
            parts.append(f'<article><h2>{title} · 已完成 {len(rows)} 轮</h2>')
            if best:
                parts.append(f'最佳验证 {criterion} {fmt(best[criterion])} · Epoch {best["epoch"]}　')
            parts.append(f'<a href="{name}.csv">导出 CSV</a><div class="plots">')
            parts.append(chart(rows, ['train_loss','val_loss']))
            keys = ['auc','accuracy','f1'] if name == 'teacher' else ['spearman','kendall','topk_overlap','attention_coverage']
            parts.append(chart(rows, [k for k in keys if k in rows[-1]]) + '</div>')
            parts.append(table(rows[::-1]) + '</article>')
        parts.append(f'<p>每张 WSI 等权。教师验证分类阈值为 0.5。学生保留前 {c.get("sample_ratio",.3):.0%}，'
                     f'至少 {c.get("min_patches",10)} 个 patch（不足时全部保留）。'
                     '覆盖率为选中 patch 的教师注意力权重之和。测试阈值分别在验证集确定。</p></body></html>')
        atomic_text(self.out/'dashboard.html', ''.join(parts))

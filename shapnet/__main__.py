import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from .reporting import Dashboard, series
from .data import read_manifest, make_folds, select_rows, load_features, validate_fold, manifest_identity
from .io import seed_all, write_json, save_checkpoint, load_checkpoint, digest, environment
from .models import build_mil, build_student
from .optim import make_optimizer, make_scheduler
from .objectives import normalize_targets, sample_pairs, objective
from .streaming import score_bag, backward_bag, select_indices
from .metrics import ranking_metrics, macro_ranking, choose_threshold, binary_metrics
from .importance import METHOD_NAMES, teacher_importance


def run(config, stages, resume=False):
    c = json.loads(Path(config).read_text())
    importance_method=c.get('importance_method','gradient')
    if importance_method not in METHOD_NAMES:
        raise ValueError('importance_method must be gradient or attention')
    loss_kind = c.get('student_loss', 'mse')
    if loss_kind == 'kl' and (importance_method != 'attention' or c.get('normalization') != 'none'
                              or c.get('temperature', 1.) != 1.):
        raise ValueError('KL requires attention, normalization=none and temperature=1')
    if loss_kind not in ('kl', 'mse', 'huber', 'pairwise', 'margin_pairwise_logistic'):
        raise ValueError('Unsupported CLI student loss')
    if c.get('mil_epochs', 100) < 1 or c.get('student_epochs', 50) < 1:
        raise ValueError('Epoch counts must be positive')
    if c['mil']['input_dim'] != c['student']['input_dim'] or c['block_size'] < 1:
        raise ValueError('Feature dimensions must agree; block_size must be positive')
    seed_all(c.get('seed', 2021))
    torch.set_num_threads(c.get('cpu_threads', 2))
    device = torch.device(c.get('device', 'cpu'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    root = Path(c['output_dir']); root.mkdir(parents=True, exist_ok=True)
    config_path = root / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != c:
        raise ValueError('Output directory already belongs to another configuration')
    write_json(config_path, c)
    write_json(root / 'environment.json', environment())
    rows = read_manifest(c['manifest'])
    split_path = root / 'splits.json'
    if split_path.exists():
        splits = json.loads(split_path.read_text())
        if splits['manifest_sha256'] != manifest_identity(rows):
            raise ValueError('Manifest changed since split creation')
    else:
        splits = make_folds(rows, c.get('folds', 3), c.get('val_ratio', .2), c.get('seed', 2021))
        write_json(split_path, splits)
    for k in c.get('run_folds', list(range(len(splits['folds'])))):
        fold = splits['folds'][k]; validate_fold(rows, fold)
        out = root / f'fold_{k}'; out.mkdir(exist_ok=True)
        train, val, test = [select_rows(rows, fold[s]) for s in ('train','val','test')]
        dashboard = Dashboard(out, c)
        def pairs_for(size, seed):
            if loss_kind in ('pairwise', 'margin_pairwise_logistic'):
                return sample_pairs(size, c.get('pair_count', 4096), seed)
            return None

        teacher = build_mil(c['mil']).to(device)
        tp = out / 'teacher.pt'; sp = out / 'student.pt'; targets_path = out / 'targets.pt'
        def features(row):
            return load_features(row, c['mil']['input_dim'])
        def probabilities(records, student=None, *, phase, epoch=None, losses=None):
            teacher.eval(); result=[]
            dashboard.update(phase, 0, len(records), epoch)
            with torch.no_grad():
                for row in records:
                    x = features(row)
                    if student is not None:
                        scores=score_bag(student,x,c['block_size'],device)
                        x=x[select_indices(scores,c.get('sample_ratio',.3), min_patches=c.get('min_patches',10))]
                    logits = teacher(x.unsqueeze(0).to(device))
                    if losses is not None:
                        label = torch.tensor([row['label']], device=device)
                        losses.append(float(F.cross_entropy(logits, label)))
                    result.append(float(logits.softmax(-1)[0,1]))
                    dashboard.update(phase, len(result), len(records), epoch, losses)
            return result
        if 'teacher' in stages:
            if tp.exists() and not resume: raise FileExistsError('Teacher already exists; omit teacher stage or choose new output_dir')
            opt=make_optimizer(teacher.parameters(),c.get('mil_optimizer','adamw'),c.get('mil_lr',2e-4),c.get('mil_weight_decay',.01))
            scheduler=make_scheduler(opt,c.get('mil_scheduler','constant'),c.get('mil_epochs',100))
            best=-1.; history=[]; start_epoch=0
            last_path=out/'teacher_last.pt'
            if resume:
                state=load_checkpoint(last_path)
                teacher.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
                if scheduler is not None: scheduler.load_state_dict(state['scheduler'])
                best=state['best']; start_epoch=state['epoch']+1; history=state['history']
                torch.set_rng_state(state['cpu_rng'])
                if device.type=='cuda': torch.cuda.set_rng_state_all(state['cuda_rng'])
            for epoch in range(start_epoch,c.get('mil_epochs',100)):
                teacher.train(); losses=[]
                dashboard.update('教师训练', 0, len(train), epoch+1)
                for j in torch.randperm(len(train)).tolist():
                    row=train[j]; opt.zero_grad(set_to_none=True)
                    loss=teacher.training_loss(features(row).unsqueeze(0).to(device),torch.tensor([row['label']],device=device))
                    if not torch.isfinite(loss): raise FloatingPointError('Teacher loss nonfinite')
                    loss.backward(); opt.step(); losses.append(float(loss.detach()))
                    dashboard.update('教师训练', len(losses), len(train), epoch+1, losses)
                val_losses = []
                probs=probabilities(val, phase='教师验证', epoch=epoch+1, losses=val_losses)
                metrics=binary_metrics([r['label'] for r in val],probs,.5)
                metrics['loss'] = sum(val_losses)/len(val_losses)
                history.append(dict(epoch=epoch,loss=sum(losses)/len(losses),lr=opt.param_groups[0]['lr'],validation=metrics))
                series(out, 'teacher', history)
                if metrics['auc']>best:
                    best=metrics['auc']; save_checkpoint(tp,{'model':teacher.state_dict(),'epoch':epoch})
                print(f'fold={k} teacher epoch={epoch+1} train_loss={history[-1]["loss"]:.6f} '
                      f'lr={history[-1]["lr"]:.6g} validation={json.dumps(metrics)}', flush=True)
                if scheduler is not None: scheduler.step()
                save_checkpoint(last_path,{'model':teacher.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict() if scheduler is not None else None,'best':best,'epoch':epoch,'history':history,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else []})
                dashboard.update('教师本轮完成', epoch=epoch+1)
        teacher.load_state_dict(load_checkpoint(tp)['model']); teacher.eval()
        if 'targets' in stages:
            if targets_path.exists(): raise FileExistsError('Targets already exist')
            targets={}
            dashboard.update('生成监督分数', 0, len(train)+len(val))
            for row in train+val:
                x=features(row).unsqueeze(0).to(device)
                values=teacher_importance(teacher,x,importance_method)
                targets[row['slide_id']]={'values':values,'feature_sha256':digest(row['feature_path'])}
                del x
                dashboard.update("生成监督分数", len(targets), len(train)+len(val))
            save_checkpoint(targets_path,{'method':METHOD_NAMES[importance_method],'teacher_sha256':digest(tp),'targets':targets})
        # Optional paired experiment: reproduce the original student's initial
        # RNG stream, even when reusing a teacher instead of retraining it.
        if c.get('student_rng_checkpoint'):
            state=load_checkpoint(c['student_rng_checkpoint'])
            torch.set_rng_state(state['cpu_rng'])
            if device.type=='cuda': torch.cuda.set_rng_state_all(state['cuda_rng'])
        student=build_student(c['student']).to(device)
        if 'student' in stages:
            if sp.exists() and not resume:
                raise FileExistsError('Student already exists')
            cache=load_checkpoint(targets_path)
            if cache.get('method')!=METHOD_NAMES[importance_method]:
                raise ValueError('Cached target method does not match importance_method')
            if cache['teacher_sha256']!=digest(tp): raise ValueError('Teacher/target identity mismatch')
            target={}
            dashboard.update('核对监督分数', 0, len(train)+len(val))
            for row in train+val:
                item=cache['targets'][row['slide_id']]
                if item['feature_sha256']!=digest(row['feature_path']): raise ValueError('Feature changed after target generation')
                target[row['slide_id']]=normalize_targets(item['values'],c.get('normalization','log'))
                dashboard.update('核对监督分数', len(target), len(train)+len(val))
            opt=make_optimizer(student.parameters(),c.get('student_optimizer','adamw'),c.get('student_lr',1e-3),c.get('student_weight_decay',.01))
            scheduler=make_scheduler(opt,c.get('student_scheduler','constant'),c.get('student_epochs',50),c.get('student_min_lr_ratio',.01))
            last_student = out/'student_last.pt'
            stale_epochs, best, history, start_epoch = 0, -float('inf'), [], 0
            if resume and last_student.exists():
                state = load_checkpoint(last_student)
                if state['targets_sha256'] != digest(targets_path):
                    raise ValueError('Targets changed since student checkpoint')
                student.load_state_dict(state['model'])
                opt.load_state_dict(state['optimizer'])
                if scheduler is not None:
                    scheduler.load_state_dict(state['scheduler'])
                stale_epochs, best, history = state['stale_epochs'], state['best'], state['history']
                start_epoch = state['epoch'] + 1
                torch.set_rng_state(state['cpu_rng'])
                if device.type == 'cuda':
                    torch.cuda.set_rng_state_all(state['cuda_rng'])
            elif resume and sp.exists():
                raise FileNotFoundError('Missing student_last.pt for resume')
            patience = c.get('student_patience', 0)
            for epoch in range(start_epoch, c.get('student_epochs', 50)):
                if patience and stale_epochs >= patience:
                    break
                student.train()
                losses = []
                dashboard.update('学生训练', 0, len(train), epoch+1)
                for j in torch.randperm(len(train)).tolist():
                    row=train[j]; x=features(row); opt.zero_grad(set_to_none=True)
                    if c.get('student_augment',False) and torch.rand(1).item()>.5:
                        x=x+torch.randn_like(x)*.01
                    pairs = pairs_for(len(x), c.get('seed',2021)+epoch*len(train)+j)
                    loss, _ = backward_bag(student, x, target[row['slide_id']], c['block_size'],
                                           device, loss_kind, pairs)
                    torch.nn.utils.clip_grad_norm_(student.parameters(), c.get('student_clip_norm',1.),
                                                   error_if_nonfinite=True)
                    opt.step()
                    losses.append(loss)
                    dashboard.update('学生训练', len(losses), len(train), epoch+1, losses)
                student.eval()
                ranks, val_losses = [], []
                dashboard.update('学生验证', 0, len(val), epoch+1)
                for j, row in enumerate(val):
                    scores = score_bag(student, features(row), c['block_size'], device)
                    slide = row['slide_id']
                    y = target[slide]
                    pairs = pairs_for(len(scores), c.get('seed',2021)+1000000+j)
                    val_loss = objective(scores, y, loss_kind, pairs)
                    if not torch.isfinite(val_loss):
                        raise FloatingPointError('Student validation loss nonfinite')
                    val_losses.append(float(val_loss))
                    attention = cache['targets'][slide]['values'] if importance_method == 'attention' else None
                    ranks.append(ranking_metrics(scores, y, c.get('sample_ratio',.3),
                                 c.get('min_patches',10), attention=attention, kl=loss_kind=='kl'))
                    dashboard.update('学生验证', len(ranks), len(val), epoch+1, val_losses)
                metrics = macro_ranking(ranks)
                metrics['loss'] = sum(val_losses)/len(val_losses)
                history.append(dict(epoch=epoch, loss=sum(losses)/len(losses),
                                    lr=opt.param_groups[0]['lr'], validation=metrics))
                series(out, 'student', history)
                criterion = metrics['spearman'] if metrics['spearman'] is not None else -metrics['mae']
                if criterion > best:
                    best, stale_epochs = criterion, 0
                    save_checkpoint(sp, {'model':student.state_dict(),'epoch':epoch})
                else:
                    stale_epochs += 1
                print(f'fold={k} student epoch={epoch+1} train_{loss_kind}={history[-1]["loss"]:.6f} '
                      f'lr={history[-1]["lr"]:.6g} validation={json.dumps(metrics)}', flush=True)
                if scheduler is not None:
                    scheduler.step()
                save_checkpoint(last_student, dict(model=student.state_dict(), optimizer=opt.state_dict(),
                    scheduler=scheduler.state_dict() if scheduler is not None else None,
                    epoch=epoch, stale_epochs=stale_epochs, best=best, history=history,
                    cpu_rng=torch.get_rng_state(), targets_sha256=digest(targets_path),
                    cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []))
                dashboard.update('学生本轮完成', epoch=epoch+1)
        if 'evaluate' in stages:
            student.load_state_dict(load_checkpoint(sp)['model']); student.eval()
            report={}
            for mode, predictor in [('baseline',None),('sampled',student)]:
                threshold=choose_threshold([r['label'] for r in val],probabilities(val,predictor,phase=mode+" 验证集选阈值"))
                report[mode]=binary_metrics([r['label'] for r in test],probabilities(test,predictor,phase=mode+" 测试集分类"),threshold)
                report[mode]['threshold_source']='validation'
            write_json(out/'metrics.json',report)
            print(json.dumps({'fold':k,**report}),flush=True)
        dashboard.update('所选阶段完成', state='completed')


def main():
    p=argparse.ArgumentParser(description='ShapNet binary WSI experiment runner')
    p.add_argument('--config',required=True)
    p.add_argument('--resume',action='store_true',help='Resume training from a last-epoch checkpoint; omit completed stages')
    p.add_argument('--stages',default='teacher,targets,student,evaluate')
    args=p.parse_args(); stages=args.stages.split(',')
    if not stages or any(s not in ['teacher','targets','student','evaluate'] for s in stages):
        p.error('Unknown stage')
    run(args.config,stages,resume=args.resume)

if __name__=='__main__': main()

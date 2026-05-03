import argparse
import os

import yaml
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

import datasets
import models
import utils
from statistics import mean
import torch
import torch.distributed as dist

torch.distributed.init_process_group(backend='nccl')
local_rank = torch.distributed.get_rank()
torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)


def make_data_loader(spec, tag=''):
    if spec is None:
        return None

    dataset = datasets.make(spec['dataset'])
    dataset = datasets.make(spec['wrapper'], args={'dataset': dataset})
    if local_rank == 0:
        log('{} dataset: size={}'.format(tag, len(dataset)))
        for k, v in dataset[0].items():
            log('  {}: shape={}'.format(k, tuple(v.shape)))

    sampler = torch.utils.data.distributed.DistributedSampler(dataset)
    loader = DataLoader(dataset, batch_size=spec['batch_size'],
        shuffle=False, num_workers=2, pin_memory=True, sampler=sampler)
    return loader


def make_data_loaders():
    train_loader = make_data_loader(config.get('train_dataset'), tag='train')
    val_loader = make_data_loader(config.get('val_dataset'), tag='val')
    return train_loader, val_loader


def eval_psnr(loader, model, eval_type=None, tag='val'):
    model.eval()

    if local_rank == 0:
        pbar = tqdm(total=len(loader), leave=False, desc=tag)
    else:
        pbar = None

    # Streaming pixel-pooled confusion-matrix counts. Accumulating full 1024²
    # pred/gt tensors across the whole loader OOMs ViT-L on T4; for `seg` we
    # only need TP/FP/FN/TN sums, which are scalar.
    if eval_type == 'seg':
        metric1, metric2, metric3, metric4 = 'iou', 'f1', 'acc', 'precision'
        threshold = 0.5
        tp = torch.zeros((), device=device)
        fp = torch.zeros((), device=device)
        fn = torch.zeros((), device=device)
        tn = torch.zeros((), device=device)
        for batch in loader:
            for k, v in batch.items():
                batch[k] = v.cuda()
            with torch.no_grad():
                pred = torch.sigmoid(model.infer(batch['inp']))
            pred_b = (pred >= threshold).float()
            gt_b = (batch['gt'] >= 0.5).float()
            tp += (pred_b * gt_b).sum()
            fp += (pred_b * (1.0 - gt_b)).sum()
            fn += ((1.0 - pred_b) * gt_b).sum()
            tn += ((1.0 - pred_b) * (1.0 - gt_b)).sum()
            if pbar is not None:
                pbar.update(1)
        if pbar is not None:
            pbar.close()
        for t in (tp, fp, fn, tn):
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        tp_v, fp_v, fn_v, tn_v = tp.item(), fp.item(), fn.item(), tn.item()
        eps = 1e-10
        iou = tp_v / (tp_v + fp_v + fn_v + eps)
        precision = tp_v / (tp_v + fp_v + eps)
        recall = tp_v / (tp_v + fn_v + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        acc = (tp_v + tn_v) / (tp_v + tn_v + fp_v + fn_v + eps)
        torch.cuda.empty_cache()
        return iou, f1, acc, precision, metric1, metric2, metric3, metric4

    if eval_type == 'f1':
        metric_fn = utils.calc_f1
        metric1, metric2, metric3, metric4 = 'f1', 'auc', 'none', 'none'
    elif eval_type == 'fmeasure':
        metric_fn = utils.calc_fmeasure
        metric1, metric2, metric3, metric4 = 'f_mea', 'mae', 'none', 'none'
    elif eval_type == 'ber':
        metric_fn = utils.calc_ber
        metric1, metric2, metric3, metric4 = 'shadow', 'non_shadow', 'ber', 'none'
    elif eval_type == 'cod':
        metric_fn = utils.calc_cod
        metric1, metric2, metric3, metric4 = 'sm', 'em', 'wfm', 'mae'

    pred_list = []
    gt_list = []
    for batch in loader:
        for k, v in batch.items():
            batch[k] = v.cuda()

        inp = batch['inp']

        with torch.no_grad():
            pred = torch.sigmoid(model.infer(inp))

        batch_pred = [torch.zeros_like(pred) for _ in range(dist.get_world_size())]
        batch_gt = [torch.zeros_like(batch['gt']) for _ in range(dist.get_world_size())]

        dist.all_gather(batch_pred, pred)
        pred_list.extend(batch_pred)
        dist.all_gather(batch_gt, batch['gt'])
        gt_list.extend(batch_gt)
        if pbar is not None:
            pbar.update(1)

    if pbar is not None:
        pbar.close()

    pred_list = torch.cat(pred_list, 1)
    gt_list = torch.cat(gt_list, 1)
    result1, result2, result3, result4 = metric_fn(pred_list, gt_list)

    return result1, result2, result3, result4, metric1, metric2, metric3, metric4


def prepare_training():
    if config.get('resume') is not None:
        model = models.make(config['model']).cuda()
        optimizer = utils.make_optimizer(
            model.parameters(), config['optimizer'])
        epoch_start = config.get('resume') + 1
    else:
        model = models.make(config['model']).cuda()
        optimizer = utils.make_optimizer(
            model.parameters(), config['optimizer'])
        epoch_start = 1
    max_epoch = config.get('epoch_max')
    lr_scheduler = CosineAnnealingLR(optimizer, max_epoch, eta_min=config.get('lr_min'))
    if local_rank == 0:
        log('model: #params={}'.format(utils.compute_num_params(model, text=True)))
    return model, optimizer, epoch_start, lr_scheduler

def train(train_loader, model):
    model.train()

    if local_rank == 0:
        pbar = tqdm(total=len(train_loader), leave=False, desc='train')
    else:
        pbar = None

    loss_list = []
    for batch in train_loader:
        for k, v in batch.items():
            batch[k] = v.to(device)
        inp = batch['inp']
        gt = batch['gt']
        model.set_input(inp, gt)
        model.optimize_parameters()
        batch_loss = [torch.zeros_like(model.loss_G) for _ in range(dist.get_world_size())]
        dist.all_gather(batch_loss, model.loss_G)
        loss_list.extend(batch_loss)
        if pbar is not None:
            pbar.update(1)

    if pbar is not None:
        pbar.close()

    loss = [i.item() for i in loss_list]
    return mean(loss)


def main(config_, save_path, args):
    global config, log, writer, log_info
    config = config_
    log, writer = utils.set_save_path(save_path, remove=False)
    with open(os.path.join(save_path, 'config.yaml'), 'w') as f:
        yaml.dump(config, f, sort_keys=False)

    train_loader, val_loader = make_data_loaders()
    if config.get('data_norm') is None:
        config['data_norm'] = {
            'inp': {'sub': [0], 'div': [1]},
            'gt': {'sub': [0], 'div': [1]}
        }

    model, optimizer, epoch_start, lr_scheduler = prepare_training()
    model.optimizer = optimizer
    lr_scheduler = CosineAnnealingLR(model.optimizer, config['epoch_max'], eta_min=config.get('lr_min'))
    model = model.cuda()
    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[args.local_rank],
        output_device=args.local_rank,
        find_unused_parameters=True,
        broadcast_buffers=False
    )
    model = model.module

    sam_checkpoint = torch.load(config['sam_checkpoint'])
    adapted = utils.adapt_patch_embed_inchans(sam_checkpoint, model.state_dict())
    if local_rank == 0 and adapted:
        log('expanded patch-embed in_chans for: {}'.format(adapted))
    model.load_state_dict(sam_checkpoint, strict=False)
    for name, para in model.named_parameters():
        # Keep patch_embed trainable so the new feature-channel filters (init
        # to zero by adapt_patch_embed_inchans) can actually learn. Also keep
        # the encoder neck trainable so SAM's feature pyramid adapts to NAIP.
        if ("image_encoder" in name
                and "prompt_generator" not in name
                and "patch_embed" not in name
                and "neck" not in name):
            para.requires_grad_(False)
    if local_rank == 0:
        model_total_params = sum(p.numel() for p in model.parameters())
        model_grad_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print('model_grad_params:' + str(model_grad_params), '\nmodel_total_params:' + str(model_total_params))

    epoch_max = config['epoch_max']
    epoch_val = config.get('epoch_val')
    max_val_v = -1e18 if config['eval_type'] != 'ber' else 1e8
    timer = utils.Timer()
    for epoch in range(epoch_start, epoch_max + 1):
        train_loader.sampler.set_epoch(epoch)
        t_epoch_start = timer.t()
        train_loss_G = train(train_loader, model)
        lr_scheduler.step()

        if local_rank == 0:
            log_info = ['epoch {}/{}'.format(epoch, epoch_max)]
            writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)
            log_info.append('train G: loss={:.4f}'.format(train_loss_G))
            writer.add_scalars('loss', {'train G': train_loss_G}, epoch)

            model_spec = config['model']
            model_spec['sd'] = model.state_dict()
            optimizer_spec = config['optimizer']
            optimizer_spec['sd'] = optimizer.state_dict()

            save(config, model, save_path, 'last')

        if (epoch_val is not None) and (epoch % epoch_val == 0):
            # Release training-time grads before eval; prevents fragmentation
            # OOMs when the eval loop allocates fresh activations.
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            train_results = eval_psnr(train_loader, model,
                eval_type=config.get('eval_type'), tag='train_eval')
            val_results = eval_psnr(val_loader, model,
                eval_type=config.get('eval_type'), tag='val')
            t_result1, t_result2, t_result3, t_result4 = train_results[:4]
            result1, result2, result3, result4, metric1, metric2, metric3, metric4 = val_results

            if local_rank == 0:
                for prefix, vals in (('train', (t_result1, t_result2, t_result3, t_result4)),
                                     ('val', (result1, result2, result3, result4))):
                    for name, value in zip((metric1, metric2, metric3, metric4), vals):
                        if name == 'none':
                            continue
                        log_info.append('{}: {}={:.4f}'.format(prefix, name, value))
                        writer.add_scalars(name, {prefix: value}, epoch)

                if config['eval_type'] != 'ber':
                    if result1 > max_val_v:
                        max_val_v = result1
                        save(config, model, save_path, 'best')
                else:
                    if result3 < max_val_v:
                        max_val_v = result3
                        save(config, model, save_path, 'best')

        if local_rank == 0:
            t = timer.t()
            prog = (epoch - epoch_start + 1) / (epoch_max - epoch_start + 1)
            t_epoch = utils.time_text(t - t_epoch_start)
            t_elapsed, t_all = utils.time_text(t), utils.time_text(t / prog)
            log_info.append('{} {}/{}'.format(t_epoch, t_elapsed, t_all))

            log(', '.join(log_info))
            writer.flush()

    # Final threshold sweep on val: report best-F1 threshold so we can pick a
    # better operating point than the hardcoded 0.5 in calc_seg_metrics.
    # Streaming form: per-threshold TP/FP/FN/TN scalars, single forward pass.
    if local_rank == 0:
        log('--- final threshold sweep on val ---')
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    thresholds = [round(0.05 * i, 2) for i in range(1, 20)]
    n_t = len(thresholds)
    th_tensor = torch.tensor(thresholds, device=device).view(n_t, 1, 1, 1, 1)
    tp = torch.zeros(n_t, device=device)
    fp = torch.zeros(n_t, device=device)
    fn = torch.zeros(n_t, device=device)
    tn = torch.zeros(n_t, device=device)
    for batch in val_loader:
        for k, v in batch.items():
            batch[k] = v.cuda()
        with torch.no_grad():
            pred = torch.sigmoid(model.infer(batch['inp']))
        gt_b = (batch['gt'] >= 0.5).float()
        # broadcast pred over thresholds → (n_t, B, C, H, W) bool, summed to scalars
        pred_b = (pred.unsqueeze(0) >= th_tensor).float()
        gt_bx = gt_b.unsqueeze(0)
        tp += (pred_b * gt_bx).sum(dim=(1, 2, 3, 4))
        fp += (pred_b * (1.0 - gt_bx)).sum(dim=(1, 2, 3, 4))
        fn += ((1.0 - pred_b) * gt_bx).sum(dim=(1, 2, 3, 4))
        tn += ((1.0 - pred_b) * (1.0 - gt_bx)).sum(dim=(1, 2, 3, 4))
    for t in (tp, fp, fn, tn):
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    if local_rank == 0:
        eps = 1e-10
        tp_v, fp_v, fn_v, tn_v = tp.cpu().tolist(), fp.cpu().tolist(), fn.cpu().tolist(), tn.cpu().tolist()
        all_f1 = []
        best = None
        for i, t in enumerate(thresholds):
            iou = tp_v[i] / (tp_v[i] + fp_v[i] + fn_v[i] + eps)
            precision = tp_v[i] / (tp_v[i] + fp_v[i] + eps)
            recall = tp_v[i] / (tp_v[i] + fn_v[i] + eps)
            f1 = 2 * precision * recall / (precision + recall + eps)
            acc = (tp_v[i] + tn_v[i]) / (tp_v[i] + tn_v[i] + fp_v[i] + fn_v[i] + eps)
            all_f1.append((t, f1))
            if best is None or f1 > best['f1']:
                best = dict(best_threshold=t, iou=iou, f1=f1, acc=acc,
                            precision=precision, recall=recall)
        log('best_threshold={:.2f}  iou={:.4f}  f1={:.4f}  acc={:.4f}  '
            'precision={:.4f}  recall={:.4f}'.format(
                best['best_threshold'], best['iou'], best['f1'],
                best['acc'], best['precision'], best['recall']))
        log('f1 by threshold: ' + ', '.join(
            '{}={:.4f}'.format(t, f) for t, f in all_f1))


def save(config, model, save_path, name):
    if config['model']['name'] == 'segformer' or config['model']['name'] == 'setr':
        if config['model']['args']['encoder_mode']['name'] == 'evp':
            prompt_generator = model.encoder.backbone.prompt_generator.state_dict()
            decode_head = model.encoder.decode_head.state_dict()
            torch.save({"prompt": prompt_generator, "decode_head": decode_head},
                       os.path.join(save_path, f"prompt_epoch_{name}.pth"))
        else:
            torch.save(model.state_dict(), os.path.join(save_path, f"model_epoch_{name}.pth"))
    else:
        torch.save(model.state_dict(), os.path.join(save_path, f"model_epoch_{name}.pth"))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default="configs/train/setr/train_setr_evp_cod.yaml")
    parser.add_argument('--name', default=None)
    parser.add_argument('--tag', default=None)
    parser.add_argument("--local_rank", type=int, default=-1, help="")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        if local_rank == 0:
            print('config loaded.')

    save_name = args.name
    if save_name is None:
        save_name = '_' + args.config.split('/')[-1][:-len('.yaml')]
    if args.tag is not None:
        save_name += '_' + args.tag
    save_path = os.path.join('./save', save_name)

    main(config, save_path, args=args)

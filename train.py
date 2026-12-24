import math
import os
import warnings

import torch
import torch.optim as optim
from accelerate import Accelerator
from torch.utils.data import DataLoader
from torchmetrics.functional import peak_signal_noise_ratio, structural_similarity_index_measure
from torchmetrics.functional.regression import mean_absolute_error
from tqdm import tqdm

from config import Config
from data import get_data
from models import *
from utils import *

warnings.filterwarnings('ignore')


def train():
    # Accelerate
    opt = Config('config.yml')
    seed_everything(opt.OPTIM.SEED)

    accelerator = Accelerator(log_with='wandb') if opt.OPTIM.WANDB else Accelerator()
    if accelerator.is_local_main_process:
        os.makedirs(opt.TRAINING.SAVE_DIR, exist_ok=True)
    device = accelerator.device

    config = {
        "dataset": opt.TRAINING.TRAIN_DIR
    }
    accelerator.init_trackers("ir", config=config)

    # Data Loader
    train_dir = opt.TRAINING.TRAIN_DIR
    val_dir = opt.TRAINING.VAL_DIR

    train_dataset = get_data(train_dir, opt.MODEL.INPUT, opt.MODEL.TARGET, 'train', opt.TRAINING.ORI,
                             {'w': opt.TRAINING.PS_W, 'h': opt.TRAINING.PS_H})
    num_workers = int(getattr(opt.TRAINING, 'NUM_WORKERS', 2))
    pin_memory = bool(getattr(opt.TRAINING, 'PIN_MEMORY', True))
    trainloader = DataLoader(dataset=train_dataset, batch_size=opt.OPTIM.BATCH_SIZE, shuffle=True, num_workers=num_workers,
                             drop_last=False, pin_memory=pin_memory)
    val_dataset = get_data(val_dir, opt.MODEL.INPUT, opt.MODEL.TARGET, 'test', opt.TRAINING.ORI,
                           {'w': opt.TRAINING.PS_W, 'h': opt.TRAINING.PS_H})
    testloader = DataLoader(dataset=val_dataset, batch_size=1, shuffle=False, num_workers=num_workers, drop_last=False,
                            pin_memory=pin_memory)

    # Model & Loss
    model = Model()
    criterion_psnr = torch.nn.SmoothL1Loss()

    # Optimizer & Scheduler
    optimizer_b = optim.AdamW(model.parameters(), lr=opt.OPTIM.LR_INITIAL, betas=(0.9, 0.999), eps=1e-8)
    scheduler_b = optim.lr_scheduler.CosineAnnealingLR(optimizer_b, opt.OPTIM.NUM_EPOCHS, eta_min=opt.OPTIM.LR_MIN)

    start_epoch = 1
    best_epoch = 1
    best_psnr = 0
    last_path = os.path.join(opt.TRAINING.SAVE_DIR, opt.MODEL.SESSION + '_last.pth')
    metrics_path = os.path.join(opt.TRAINING.SAVE_DIR, 'metrics.csv')

    if opt.TRAINING.RESUME and os.path.exists(last_path):
        resume_state = load_training_checkpoint(last_path)
        load_checkpoint(model, last_path)
        if 'optimizer' in resume_state:
            optimizer_b.load_state_dict(resume_state['optimizer'])
        if 'scheduler' in resume_state:
            scheduler_b.load_state_dict(resume_state['scheduler'])
        start_epoch = int(resume_state.get('epoch', 0)) + 1
        best_epoch = int(resume_state.get('best_epoch', start_epoch - 1))
        best_psnr = float(resume_state.get('best_psnr', 0))
        if accelerator.is_local_main_process:
            print('resume from {}, start epoch {}'.format(last_path, start_epoch))

    trainloader, testloader = accelerator.prepare(trainloader, testloader)
    model = accelerator.prepare(model)
    optimizer_b, scheduler_b = accelerator.prepare(optimizer_b, scheduler_b)

    if accelerator.is_local_main_process and not os.path.exists(metrics_path):
        with open(metrics_path, 'w') as f:
            f.write('epoch,train_loss,mae,psnr,ssim,best_psnr,best_epoch,lr\n')

    size = len(testloader)

    # training
    for epoch in range(start_epoch, opt.OPTIM.NUM_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for _, data in enumerate(tqdm(trainloader, disable=not accelerator.is_local_main_process)):
            # get the inputs; data is a list of [target, input, filename]
            inp = data[0].contiguous()
            tar = data[1]

            # forward
            optimizer_b.zero_grad()
            res = model(inp)

            loss_psnr = criterion_psnr(res, tar)
            loss_ssim = 1 - structural_similarity_index_measure(res, tar, data_range=1)

            train_loss = loss_psnr + 0.2 * loss_ssim
            if not torch.isfinite(train_loss):
                raise RuntimeError('Non-finite training loss at epoch {}: {}'.format(epoch, train_loss.item()))

            # backward
            try:
                accelerator.backward(train_loss)
                optimizer_b.step()
            except RuntimeError as exc:
                if 'out of memory' in str(exc).lower():
                    if torch.cuda.is_available():
                        print('CUDA OOM at epoch {}, batch size {}, allocated {:.2f} GiB, reserved {:.2f} GiB'.format(
                            epoch,
                            opt.OPTIM.BATCH_SIZE,
                            torch.cuda.memory_allocated() / (1024 ** 3),
                            torch.cuda.memory_reserved() / (1024 ** 3),
                        ), flush=True)
                    raise RuntimeError(
                        'CUDA out of memory during training with batch size {}. '
                        'Retry with a smaller batch size.'.format(opt.OPTIM.BATCH_SIZE)
                    ) from exc
                raise

            running_loss += train_loss.item()
            n_batches += 1

        scheduler_b.step()
        mean_train_loss = running_loss / max(n_batches, 1)
        if accelerator.is_local_main_process:
            print('epoch: {}, train_loss: {}, finite: {}'.format(
                epoch, mean_train_loss, math.isfinite(mean_train_loss)))

        # testing
        if epoch % opt.TRAINING.VAL_AFTER_EVERY == 0:
            model.eval()
            psnr = 0
            ssim = 0
            mae = 0
            for _, data in enumerate(tqdm(testloader, disable=not accelerator.is_local_main_process)):
                # get the inputs; data is a list of [targets, inputs, filename]
                inp = data[0].contiguous()
                tar = data[1]

                with torch.no_grad():
                    res = model(inp)

                res, tar = accelerator.gather((res, tar))

                psnr += peak_signal_noise_ratio(res, tar, data_range=1).item()
                ssim += structural_similarity_index_measure(res, tar, data_range=1).item()
                mae += mean_absolute_error(torch.mul(res, 255), torch.mul(tar, 255)).item()

            psnr /= size
            ssim /= size
            mae /= size

            if psnr > best_psnr:
                # save model
                best_epoch = epoch
                best_psnr = psnr
                save_checkpoint({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'best_epoch': best_epoch,
                    'best_psnr': best_psnr,
                }, epoch, opt.MODEL.SESSION, opt.TRAINING.SAVE_DIR)

            if accelerator.is_local_main_process:
                save_last_checkpoint({
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer_b.state_dict(),
                    'scheduler': scheduler_b.state_dict(),
                    'epoch': epoch,
                    'best_epoch': best_epoch,
                    'best_psnr': best_psnr,
                }, opt.MODEL.SESSION, opt.TRAINING.SAVE_DIR)
                with open(metrics_path, 'a') as f:
                    f.write('{},{},{},{},{},{},{},{}\n'.format(
                        epoch, mean_train_loss, mae, psnr, ssim, best_psnr, best_epoch,
                        optimizer_b.param_groups[0]['lr']))

            accelerator.log({
                "PSNR": psnr,
                "SSIM": ssim,
                "MAE": mae,
            }, step=epoch)

            if accelerator.is_local_main_process:
                print(
                    "epoch: {}, MAE:{}, PSNR: {}, SSIM: {}, best PSNR: {}, best epoch: {}"
                    .format(epoch, mae, psnr, ssim, best_psnr, best_epoch))

    accelerator.end_training()


if __name__ == '__main__':
    train()

"""Find the largest batch size that fits the actual training step."""

import argparse
import gc

import torch
from torchmetrics.functional import structural_similarity_index_measure

from models import Model


def try_batch(batch_size):
    device = torch.device('cuda')
    model = Model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, betas=(0.9, 0.999), eps=1e-8)
    criterion = torch.nn.SmoothL1Loss()
    inp = torch.rand(batch_size, 3, 256, 256, device=device)
    tar = torch.rand(batch_size, 3, 256, 256, device=device)
    optimizer.zero_grad()
    pred = model(inp)
    loss = criterion(pred, tar) + 0.2 * (1 - structural_similarity_index_measure(pred, tar, data_range=1))
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    del model, optimizer, inp, tar, pred, loss
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates', default='16,8,4,2,1')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available')

    chosen = None
    for batch_size in [int(x) for x in args.candidates.split(',')]:
        try:
            try_batch(batch_size)
            print('batch {} ok'.format(batch_size), flush=True)
            chosen = batch_size
            break
        except RuntimeError as exc:
            print('batch {} failed: {}'.format(batch_size, str(exc).split('\n')[0]), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            if 'out of memory' not in str(exc).lower():
                raise
    if chosen is None:
        raise SystemExit('no candidate batch size fitted')
    print('chosen_batch={}'.format(chosen), flush=True)


if __name__ == '__main__':
    main()

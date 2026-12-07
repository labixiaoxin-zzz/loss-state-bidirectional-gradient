"""Minimal integration template; replace the toy model/data with your project."""

import torch
from torch import nn
from loss_state_bidirectional import (
    LossStateBidirectionalPlugin,
    LossVarianceLRScheduler,
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Illustrative values only. Tune these for the target dataset.
    plugin = LossStateBidirectionalPlugin(
        l_on=0.30, delta_on=0.01, k_on=2,
        l_off=0.20, v_off=0.01, k_off=2,
        k=5.0, min_threshold=0.1,
    ).to(device)
    lr_scheduler = LossVarianceLRScheduler(optimizer)

    # Toy data: replace with your own DataLoader.
    generator = torch.Generator().manual_seed(7)
    features = torch.randn(128, 16, generator=generator)
    labels = (torch.rand(128, generator=generator) > 0.5).float()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(features, labels),
        batch_size=16, shuffle=True,
    )

    for epoch in range(5):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x).squeeze(-1)
            loss = plugin(logits, y)
            loss.backward()
            optimizer.step()

        stats = plugin.end_epoch()
        lr_info = lr_scheduler.step(
            optimizer=optimizer,
            stage=stats["stage_for_next_epoch"],
            transition=stats["transition"],
            mean_loss=stats["raw_bce_mean"],
            variance=stats["raw_bce_variance"],
        )
        print({"epoch": epoch + 1, "stats": stats, "lr": lr_info["lr"]})


if __name__ == "__main__":
    main()

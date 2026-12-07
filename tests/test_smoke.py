import torch

from loss_state_bidirectional import (
    LossStateBidirectionalPlugin,
    LossVarianceLRScheduler,
)


def test_plugin_forward_and_epoch_end():
    plugin = LossStateBidirectionalPlugin(
        l_on=0.0, delta_on=0.01, k_on=2,
        l_off=0.0, v_off=0.0, k_off=2,
        k=5.0, min_threshold=0.1,
    )
    logits = torch.tensor([0.2, -0.4, 1.0], requires_grad=True)
    targets = torch.tensor([1.0, 0.0, 1.0])
    loss = plugin(logits, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None
    stats = plugin.end_epoch()
    assert stats["sample_count"] == 3
    assert stats["raw_bce_mean"] >= 0.0


def test_lr_controller_initializes_and_steps():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
    scheduler = LossVarianceLRScheduler(optimizer)
    result = scheduler.step(
        optimizer=optimizer,
        stage="stage1",
        transition=None,
        mean_loss=0.5,
        variance=0.1,
    )
    assert result["lr"] == scheduler.current_lr
    assert optimizer.param_groups[0]["lr"] == scheduler.current_lr

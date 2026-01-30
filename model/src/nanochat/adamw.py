import torch
from torch import Tensor

class AdamW_CPU(torch.optim.Optimizer):
    """
    CPU-friendly version of the specialized AdamW.
    Removed distributed sharding and futures.
    """
    def __init__(self, param_groups, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999), 
                 eps: float = 1e-8, weight_decay: float = 0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            eps = group['eps']
            wd = group['weight_decay']
            lr = group['lr']

            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = torch.tensor(0, dtype=torch.int64)
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)

                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                state['step'] += 1
                t = state['step']

                # 1. Decoupled Weight Decay
                if wd != 0:
                    # Apply multipliers if they exist (custom to this specific model)
                    eff_wd = lr * wd * getattr(p, "wd_mul", 1.0)
                    p.mul_(1 - eff_wd)

                # 2. Update running averages
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # 3. Bias corrections
                bias_corr1 = 1 - beta1 ** t
                bias_corr2 = 1 - beta2 ** t

                # 4. Compute step
                # Note: custom model might have p.lr_mul
                step_lr = lr * getattr(p, "lr_mul", 1.0)
                
                denom = (exp_avg_sq / bias_corr2).sqrt().add_(eps)
                step_size = step_lr / bias_corr1
                
                # Update parameter
                p.addcdiv_(exp_avg, denom, value=-step_size)
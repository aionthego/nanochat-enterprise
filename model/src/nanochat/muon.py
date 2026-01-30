import torch

class Muon_CPU(torch.optim.Optimizer):
    """
    Muon: Newton-Schulz Orthogonalization Optimizer.
    Simplified for single-device CPU usage.
    """
    def __init__(self, params, lr=0.02, momentum=0.95, n_iters=5):
        defaults = dict(lr=lr, momentum=momentum, n_iters=n_iters)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            n_iters = group['n_iters']

            for p in group['params']:
                if p.grad is None:
                    continue
                
                g = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state['momentum'] = torch.zeros_like(p)

                # Update momentum
                buf = state['momentum']
                buf.mul_(momentum).add_(g)
                
                # Get the update direction
                X = buf.clone()
                
                # Muon works on 2D matrices. If it's a 4D conv kernel, flatten it.
                if X.ndim > 2:
                    X = X.view(X.size(0), -1)

                # Newton-Schulz Orthogonalization
                # This makes the update matrix "orthonormal"
                X = self.zeropower_via_newtonschulz5(X, n_iters)
                
                # Reshape back to original parameter shape
                X = X.view_as(p)
                
                # Apply the update
                # The scale factor 0.5 * max(rows, cols)^0.5 is often used in Muon
                scale = max(p.shape[0], p.shape[1] if p.ndim > 1 else 1)**0.5
                p.add_(X, alpha=-lr * scale)

    def zeropower_via_newtonschulz5(self, G, steps=5):
        """
        Newton-Schulz iteration to orthogonalize the update matrix.
        """
        a, b, c = (3.4445, -4.7750,  2.0315)
        X = G.to(torch.float32) # Ensure precision for the matrix math
        
        # Normalize the matrix
        X /= (X.norm() + 1e-7)
        
        # If matrix is "tall", work with the transpose
        if X.size(0) > X.size(1):
            X = X.T

        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = (a * torch.eye(X.size(0), device=X.device) + B) @ X
        
        return X.to(G.dtype)
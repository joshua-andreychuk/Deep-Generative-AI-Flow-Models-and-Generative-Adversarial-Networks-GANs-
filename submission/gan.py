import torch
from torch.nn import functional as F


def loss_nonsaturating_d(g, d, x_real, *, device):
    """
    Arguments:
    - g (codebase.network.Generator): The generator network
    - d (codebase.network.Discriminator): The discriminator network
      - Note that d outputs logits
    - x_real (torch.Tensor): training data samples (64, 1, 28, 28)
    - device (torch.device): 'cpu' by default

    Returns:
    - d_loss (torch.Tensor): nonsaturating discriminator loss
    """
    batch_size = x_real.shape[0]
    z = torch.randn(batch_size, g.dim_z, device=device)

    d_loss = None
    # You may find some or all of the below useful:
    #   - F.binary_cross_entropy_with_logits
    ### START CODE HERE ###
    ### START CODE HERE ###
    # generate fake images
    x_fake = g(z)
    # discriminator logits for real and fake
    logits_real = d(x_real)
    logits_fake = d(x_fake.detach())  # detach so generator isn't updated here

    # real should be classified as 1, fake as 0
    labels_real = torch.ones_like(logits_real, device=device)
    labels_fake = torch.zeros_like(logits_fake, device=device)

    loss_real = F.binary_cross_entropy_with_logits(logits_real, labels_real)
    loss_fake = F.binary_cross_entropy_with_logits(logits_fake, labels_fake)
    d_loss = loss_real + loss_fake

    return d_loss
    ### END CODE HERE ###
    ### END CODE HERE ###
    raise NotImplementedError

def loss_nonsaturating_g(g, d, x_real, *, device):
    """
    Arguments:
    - g (codebase.network.Generator): The generator network
    - d (codebase.network.Discriminator): The discriminator network
      - Note that d outputs logits
    - x_real (torch.Tensor): training data samples (64, 1, 28, 28)
    - device (torch.device): 'cpu' by default

    Returns:
    - g_loss (torch.Tensor): nonsaturating generator loss
    """
    batch_size = x_real.shape[0]
    z = torch.randn(batch_size, g.dim_z, device=device)
    g_loss = None
    
    # You may find some or all of the below useful:
    #   - F.logsigmoid
    ### START CODE HERE ###
    ### START CODE HERE ###
    # generate fake images
    x_fake = g(z)
    # discriminator logits on those fake images
    logits_fake = d(x_fake)
    # generator wants discriminator to predict 1
    labels_fake = torch.ones_like(logits_fake, device=device)
    # non-saturating generator loss = -E[log D(G(z))]
    g_loss = F.binary_cross_entropy_with_logits(logits_fake, labels_fake)

    return g_loss
    ### END CODE HERE ###
    ### END CODE HERE ###
    raise NotImplementedError


def conditional_loss_nonsaturating_d(g, d, x_real, y_real, *, device):
    """
    Arguments:
    - g (codebase.network.ConditionalGenerator): The generator network
    - d (codebase.network.ConditionalDiscriminator): The discriminator network
      - Note that d outputs logits
    - x_real (torch.Tensor): training data samples (64, 1, 28, 28)
    - y_real (torch.Tensor): training data labels (64)
    - device (torch.device): 'cpu' by default

    Returns:
    - d_loss (torch.Tensor): nonsaturating conditional discriminator loss
    """
    batch_size = x_real.shape[0]
    z = torch.randn(batch_size, g.dim_z, device=device)
    d_loss = None

    ### START CODE HERE ###
    ### START CODE HERE ###
    # generate fake images conditioned on the same labels
    x_fake = g(z, y_real)
    # real logits
    logits_real = d(x_real, y_real)
    # fake logits (detach so D isn’t back‐prop into G here)
    logits_fake = d(x_fake.detach(), y_real)
    # BCE real vs. 1’s
    loss_real = F.binary_cross_entropy_with_logits(logits_real,
                                                   torch.ones_like(logits_real))
    # BCE fake vs. 0’s
    loss_fake = F.binary_cross_entropy_with_logits(logits_fake,
                                                   torch.zeros_like(logits_fake))
    d_loss = loss_real + loss_fake
    return d_loss
    ### END CODE HERE ###
    ### END CODE HERE ###
    raise NotImplementedError


def conditional_loss_nonsaturating_g(g, d, x_real, y_real, *, device):
    """
    Arguments:
    - g (codebase.network.ConditionalGenerator): The generator network
    - d (codebase.network.ConditionalDiscriminator): The discriminator network
      - Note that d outputs logits
    - x_real (torch.Tensor): training data samples (64, 1, 28, 28)
    - y_real (torch.Tensor): training data labels (64)
    - device (torch.device): 'cpu' by default

    Returns:
    - g_loss (torch.Tensor): nonsaturating conditional discriminator loss
    """
    batch_size = x_real.shape[0]
    z = torch.randn(batch_size, g.dim_z, device=device)
    g_loss = None

    ### START CODE HERE ###
    ### START CODE HERE ###
    # generate fake images conditioned on labels
    x_fake = g(z, y_real)
    # get D’s logits on these fakes
    logits_fake = d(x_fake, y_real)
    # non‐saturating G loss: push D(fake) → 1
    g_loss = F.binary_cross_entropy_with_logits(logits_fake,
                                                torch.ones_like(logits_fake))
    return g_loss
    ### END CODE HERE ###
    ### END CODE HERE ###
    raise NotImplementedError


def loss_wasserstein_gp_d(g, d, x_real, *, device):
    """
    Arguments:
    - g (codebase.network.Generator): The generator network
    - d (codebase.network.Discriminator): The discriminator network
      - Note that d outputs value of discriminator
    - x_real (torch.Tensor): training data samples (64, 1, 28, 28)
    - device (torch.device): 'cpu' by default

    Returns:
    - d_loss (torch.Tensor): wasserstein discriminator loss
    """
    batch_size = x_real.shape[0]
    z = torch.randn(batch_size, g.dim_z, device=device)
    d_loss = None

    # You may find some or all of the below useful:
    #   - torch.rand
    #   - torch.autograd.grad(..., create_graph=True)
    ### START CODE HERE ###
    ### START CODE HERE ###
    # 1) sample fake images and detach
    x_fake = g(z).detach()
    # 2) scores on real & fake
    real_scores = d(x_real)
    fake_scores = d(x_fake)
    # 3) interpolate the *right* way for gradient penalty
    eps   = torch.rand(batch_size, 1, 1, 1, device=device)
    x_hat = eps * x_fake + (1 - eps) * x_real
    x_hat.requires_grad_(True)
    # 4) D(x̂) and its gradients w.r.t. x̂
    d_hat = d(x_hat)
    grads = torch.autograd.grad(outputs=d_hat.sum(),
                                inputs=x_hat,
                                create_graph=True)[0]
    # 5) penalty
    grad_norm = grads.view(batch_size, -1).norm(2, dim=1)
    gp        = ((grad_norm - 1)**2).mean()
    # 6) λ = 10
    lambda_gp = 10
    # 7) final loss
    d_loss = fake_scores.mean() - real_scores.mean() + lambda_gp * gp
    return d_loss
    ### END CODE HERE ###
    ### END CODE HERE ###
    raise NotImplementedError


def loss_wasserstein_gp_g(g, d, x_real, *, device):
    """
    Arguments:
    - g (codebase.network.Generator): The generator network
    - d (codebase.network.Discriminator): The discriminator network
      - Note that d outputs value of discriminator
    - x_real (torch.Tensor): training data samples (64, 1, 28, 28)
    - device (torch.device): 'cpu' by default

    Returns:
    - g_loss (torch.Tensor): wasserstein generator loss
    """
    batch_size = x_real.shape[0]
    z = torch.randn(batch_size, g.dim_z, device=device)
    g_loss = None
    
    ### START CODE HERE ###
    ### START CODE HERE ###
    # simple WGAN-GP generator loss: push D(G(z)) upward
    x_fake = g(z)
    g_loss = -d(x_fake).mean()
    return g_loss
    ### END CODE HERE ###
    ### END CODE HERE ###
    raise NotImplementedError
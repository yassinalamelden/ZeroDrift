import pytest
import torch

from models.resmlp import ProjectionHead, ResidualBlock, build_model
from utils.config import load_config
from utils.seed import set_seed

IN_DIM = 2568


@pytest.fixture
def cfg():
    return load_config()


def test_output_shapes(cfg):
    logit, z = build_model(cfg, IN_DIM)(torch.randn(8, IN_DIM))
    assert logit.shape == (8,) and z.shape == (8, cfg["model"]["embedding_dim"]) == (8, 128)


def test_config_controls_the_blocks(cfg):
    def widths(model):
        return [b.body[1].out_features for b in model.encoder if isinstance(b, ResidualBlock)]

    assert widths(build_model(cfg, IN_DIM)) == cfg["model"]["block_dims"] == [512, 512, 256, 128]
    cfg["model"].update(block_dims=[64, 32], batchnorm=False)
    small = build_model(cfg, IN_DIM)
    assert widths(small) == [64, 32]
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in small.modules())


def test_unknown_model_is_rejected(cfg):
    cfg["model"]["name"] = "ft_transformer"
    with pytest.raises(ValueError, match="ft_transformer"):
        build_model(cfg, IN_DIM)


def test_same_seed_gives_same_weights(cfg):
    def weights(seed):
        set_seed(seed)
        return torch.cat([p.flatten() for p in build_model(cfg, IN_DIM).parameters()])

    assert torch.equal(weights(1), weights(1)) and not torch.equal(weights(1), weights(2))


def test_every_weight_gets_a_gradient(cfg):
    model = build_model(cfg, IN_DIM)
    model(torch.randn(16, IN_DIM))[0].sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_a_score_does_not_depend_on_the_rest_of_the_batch(cfg):
    model = build_model(cfg, IN_DIM).eval()
    x = torch.randn(16, IN_DIM)
    with torch.no_grad():
        assert torch.allclose(model(x)[0][3], model(x[3:4])[0][0], atol=1e-5)


def test_can_memorize_a_tiny_batch_with_random_labels(cfg):
    """If this fails, something in the model blocks learning."""
    set_seed(0)
    x, y = torch.randn(64, IN_DIM), torch.randint(0, 2, (64,)).float()
    model = build_model(cfg, IN_DIM)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(60):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(model(x)[0], y).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        assert ((model(x)[0] > 0) == y.bool()).all()


def test_projection_head_returns_unit_vectors(cfg):
    p = ProjectionHead(128, cfg["model"]["projection_dim"])(torch.randn(8, 128))
    assert p.shape == (8, 64) and torch.allclose(p.norm(dim=1), torch.ones(8), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_mixed_precision_on_gpu(cfg):
    model = build_model(cfg, IN_DIM).cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        logit, _ = model(torch.randn(32, IN_DIM, device="cuda") * 10)
    assert torch.isfinite(logit).all()

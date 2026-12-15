import pytest
import torch
import torch.nn.functional as F


def _reference_pre_reduce(x, pre, out_dtype):
    return torch.sum(pre.unsqueeze(-1) * x, dim=-2).to(out_dtype)


def _reference_post_expand(x, residual, post, comb):
    # comb is [..., src, out]; the post-expand mixes residuals as
    # matmul(comb.T, residual) == sum_src comb[src, out] * residual[src].
    y = post.unsqueeze(-1) * x.float().unsqueeze(-2)
    y += torch.matmul(comb.float().transpose(-1, -2), residual.float())
    return y.to(x.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
class TestHcPrePost:

    @pytest.fixture(autouse=True)
    def _seed(self):
        torch.manual_seed(0)

    @pytest.mark.parametrize('lead_shape, dim', [
        ((2, 3), 128),
        ((5,), 257),
    ])
    def test_pre_reduce(self, lead_shape, dim):
        from lmdeploy.pytorch.nn import HcPrePost
        hc_mult = 4
        x = torch.randn(*lead_shape, hc_mult, dim, device='cuda', dtype=torch.float32)
        pre = torch.randn(*lead_shape, hc_mult, device='cuda', dtype=torch.float32)

        op = HcPrePost(hc_mult)
        out = op.pre_reduce(x, pre, torch.bfloat16)
        ref = _reference_pre_reduce(x, pre, torch.bfloat16)

        assert out.shape == (*lead_shape, dim)
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)

    def test_pre(self):
        from lmdeploy.pytorch.kernels.cuda.dsv4.hc_split_sinkhorn import hc_split_sinkhorn
        from lmdeploy.pytorch.nn import HcPrePost, rms_scale
        hc_mult = 4
        sinkhorn_iters = 3
        sinkhorn_eps = 1e-6
        norm_eps = 1e-6
        lead_shape = (2, 3)
        dim = 128
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * dim

        x = torch.randn(*lead_shape, hc_mult, dim, device='cuda', dtype=torch.bfloat16)
        hc_fn = torch.randn(mix_hc, hc_dim, device='cuda', dtype=torch.float32)
        hc_scale = torch.randn(3, device='cuda', dtype=torch.float32)
        hc_base = torch.randn(mix_hc, device='cuda', dtype=torch.float32)

        op = HcPrePost(hc_mult, sinkhorn_iters, sinkhorn_eps)
        out, post, comb = op.pre(x, hc_fn, hc_scale, hc_base, norm_eps)

        x_flat = x.flatten(2).float()
        mixes = rms_scale(F.linear(x_flat, hc_fn), x_flat, eps=norm_eps)
        pre_ref, post_ref, comb_ref = hc_split_sinkhorn(
            mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, sinkhorn_eps)
        out_ref = _reference_pre_reduce(x_flat.view_as(x), pre_ref, x.dtype)

        assert out.shape == (*lead_shape, dim)
        assert post.shape == (*lead_shape, hc_mult)
        assert comb.shape == (*lead_shape, hc_mult, hc_mult)
        torch.testing.assert_close(out.float(), out_ref.float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(post, post_ref, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(comb, comb_ref, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize('lead_shape, dim', [
        ((2, 3), 128),
        ((5,), 257),
    ])
    def test_post_expand(self, lead_shape, dim):
        from lmdeploy.pytorch.nn import HcPrePost
        hc_mult = 4
        x = torch.randn(*lead_shape, dim, device='cuda', dtype=torch.bfloat16)
        residual = torch.randn(*lead_shape, hc_mult, dim, device='cuda', dtype=torch.bfloat16)
        post = torch.randn(*lead_shape, hc_mult, device='cuda', dtype=torch.float32)
        comb = torch.randn(*lead_shape, hc_mult, hc_mult, device='cuda', dtype=torch.float32)

        op = HcPrePost(hc_mult)
        out = op.post_expand(x, residual, post, comb)
        ref = _reference_post_expand(x, residual, post, comb)

        assert out.shape == (*lead_shape, hc_mult, dim)
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)

    def test_int64_row_offsets(self):
        from lmdeploy.pytorch.kernels.cuda.dsv4.hc_prepost import (
            _hc_post_expand_kernel,
            _hc_pre_reduce_kernel,
            _hc_pre_reduce_norm_kernel,
        )

        # Row 2 * stride_n == 2**31, which wraps negative in signed int32.
        stride_n = 1 << 30
        rows, hc_mult, dim = 3, 4, 32
        elem_size = torch.tensor([], dtype=torch.bfloat16).element_size()
        buf_elems = (rows - 1) * stride_n + hc_mult * dim
        if torch.cuda.mem_get_info()[0] < buf_elems * elem_size + (1 << 30):
            pytest.skip('Insufficient GPU memory for int64 offset test')

        buf = torch.zeros(buf_elems, device='cuda', dtype=torch.bfloat16)
        x_view = buf.as_strided((rows, hc_mult, dim), (stride_n, dim, 1))
        for row_idx, val in enumerate((1.0, 2.0, 3.0)):
            x_view[row_idx].fill_(val)

        pre = torch.full((rows, hc_mult), 0.25, device='cuda', dtype=torch.float32)
        out_pre = torch.empty((rows, dim), device='cuda', dtype=torch.bfloat16)
        _hc_pre_reduce_kernel[(rows, 1)](
            x_view,
            pre,
            out_pre,
            *x_view.stride(),
            *pre.stride(),
            *out_pre.stride(),
            dim,
            hc_mult,
            32,
            num_warps=4,
        )
        expected_rows = torch.tensor([[1.0], [2.0], [3.0]], device='cuda').expand(rows, dim)
        torch.testing.assert_close(out_pre.float(), expected_rows, atol=1e-2, rtol=1e-2)

        weight = torch.full((dim, ), 2.0, device='cuda', dtype=torch.bfloat16)
        out_norm = torch.empty((rows, dim), device='cuda', dtype=torch.bfloat16)
        _hc_pre_reduce_norm_kernel[(rows, )](
            x_view,
            pre,
            weight,
            out_norm,
            *x_view.stride(),
            *pre.stride(),
            dim,
            hc_mult,
            1e-6,
            32,
            num_warps=1,
        )
        torch.testing.assert_close(out_norm.float(), torch.full((rows, dim), 2.0, device='cuda'), atol=1e-2, rtol=1e-2)

        x_small = torch.ones((rows, dim), device='cuda', dtype=torch.bfloat16)
        post = torch.ones((rows, hc_mult), device='cuda', dtype=torch.float32)
        comb = torch.full((rows, hc_mult, hc_mult), 0.25, device='cuda', dtype=torch.float32)
        out_small = torch.empty((rows, hc_mult, dim), device='cuda', dtype=torch.bfloat16)
        out_fp32 = torch.empty((rows, hc_mult, dim), device='cuda', dtype=torch.float32)
        _hc_post_expand_kernel[(rows * hc_mult, 1)](
            x_small,
            x_view,
            post,
            comb,
            out_small,
            out_fp32,
            *x_small.stride(),
            *x_view.stride(),
            *post.stride(),
            comb.stride(0),
            comb.stride(2),
            comb.stride(1),
            *out_small.stride(),
            dim,
            hc_mult,
            32,
            True,
            num_warps=4,
        )
        expected_expand = torch.tensor([2.0, 3.0, 4.0], device='cuda')[:, None, None].expand(rows, hc_mult, dim)
        torch.testing.assert_close(out_small.float(), expected_expand, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(out_fp32, expected_expand, atol=1e-2, rtol=1e-2)

        # Also test out_ptr offset >= 2**31 by reusing the same strided buffer as output.
        residual_small = torch.ones((rows, hc_mult, dim), device='cuda', dtype=torch.bfloat16)
        for row_idx, val in enumerate((1.0, 2.0, 3.0)):
            residual_small[row_idx].fill_(val)
        buf.zero_()
        _hc_post_expand_kernel[(rows * hc_mult, 1)](
            x_small,
            residual_small,
            post,
            comb,
            x_view,
            None,
            *x_small.stride(),
            *residual_small.stride(),
            *post.stride(),
            comb.stride(0),
            comb.stride(2),
            comb.stride(1),
            *x_view.stride(),
            dim,
            hc_mult,
            32,
            False,
            num_warps=4,
        )
        torch.testing.assert_close(x_view.float(), expected_expand, atol=1e-2, rtol=1e-2)

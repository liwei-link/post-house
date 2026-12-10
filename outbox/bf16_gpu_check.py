#!/usr/bin/env python3
"""bf16 cumprod 2D (267,32) dim=1 —— NPU(GPU-order SIMT) vs GPU(Triton GPU) 对齐检查.

两个失败用例本是一个计算:
  test_cumprod[False-bfloat16--1-triton_cumprod_2D-267-32]  (dim=-1)
  test_cumprod[False-bfloat16-1-triton_cumprod_2D-267-32]   (dim=1)
2D 张量的 dim=-1 与 dim=1 同为最内轴, 内核 constexpr 完全一致 → 只需跑 dim=1.

GPU 端 NVIDIA triton 要求 tl.arange 为 2 的幂: 行维 pad 到 512 再跑,
各链(axis=1)相互独立, 行 padding 不影响前 267 行结果, 存回时取前 267 行.

模式:
  npu-dump   在 NPU 上生成输入(seed=20, 与套件完全一致)、运行、保存 x/y/ref 到 bf16_case_npu.pt
  gpu-run    在 GPU 上加载 bf16_case_npu.pt 的 x(逐字节相同), 运行, 保存 y 到 bf16_case_gpu.pt
             并打印 GPU vs torch 的失配位置(对照 NPU 的 (12,3)/(13,6)/(16,19))
  compare    逐位对比 bf16_case_npu.pt 的 y 与 bf16_case_gpu.pt 的 y (目标: 0 ULP)
"""
import argparse
import sys
import torch
import triton
import triton.language as tl

SHAPE = (267, 32)
LP = 512          # 行维 pad 到 2 的幂（GPU 端 arange 限制）
M = 32
DIM = 1
RTOL = ATOL = 5e-3  # 套件 bf16 容差


@triton.jit
def cumprod_2d_kernel(in_ptr0, out_ptr0, dim: tl.constexpr, L: tl.constexpr, M: tl.constexpr):
    Lidx = tl.arange(0, L)
    Midx = tl.arange(0, M)
    idx = Lidx[:, None] * M + Midx[None, :]
    x = tl.load(in_ptr0 + idx)
    ret = tl.cumprod(x, axis=dim)
    tl.store(out_ptr0 + idx, ret)


def to_dev(t, dev):
    return t.npu() if dev == 'npu' else t.cuda()


def run_kernel(x_dev, dev):
    """x_dev: (267,32) bf16 on device → (267,32) 结果（pad 到 512 行跑，取前 267 行）"""
    xp = torch.zeros((LP, M), dtype=torch.bfloat16, device=x_dev.device)
    xp[:SHAPE[0]] = x_dev
    yp = torch.zeros((LP, M), dtype=torch.bfloat16, device=x_dev.device)
    cumprod_2d_kernel[(1,)](xp, yp, DIM, LP, M)
    return yp[:SHAPE[0]].contiguous()


def mismatch_report(y, ref, tag):
    y32, r32 = y.to(torch.float32), ref.to(torch.float32)
    ok = torch.isclose(r32, y32, rtol=RTOL, atol=ATOL, equal_nan=True)
    bad = (~ok).nonzero()
    print(f"[{tag}] vs torch(rtol={RTOL}): 失配 {bad.shape[0]}/{y32.numel()}")
    for idx in bad[:8]:
        i = tuple(idx.tolist())
        print(f"    {i}: kernel={y32[i].item()} ref={r32[i].item()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['npu-dump', 'gpu-run', 'compare'])
    args = ap.parse_args()

    if args.mode == 'npu-dump':
        sys.path.insert(0, '/home/l00484309/src/cumprod')
        import test_common
        x_cpu = test_common.generate_tensor(SHAPE, 'bfloat16', seed=20)
        x = x_cpu.npu()
        y = run_kernel(x, 'npu')
        ref = torch.cumprod(x_cpu, dim=DIM)
        torch.save({'x': x_cpu, 'y_npu': y.cpu(), 'ref': ref}, 'bf16_case_npu.pt')
        print(f"[npu-dump] 已保存 bf16_case_npu.pt (x/y_npu/ref)")
        mismatch_report(y.cpu(), ref, 'npu-dump')

    elif args.mode == 'gpu-run':
        d = torch.load('bf16_case_npu.pt')
        x = d['x'].cuda()
        y = run_kernel(x, 'gpu')
        ref = torch.cumprod(d['x'], dim=DIM)
        torch.save({'y_gpu': y.cpu()}, 'bf16_case_gpu.pt')
        print("[gpu-run] 已保存 bf16_case_gpu.pt")
        mismatch_report(y.cpu(), ref, 'gpu-run')

    else:  # compare
        dn = torch.load('bf16_case_npu.pt')
        dg = torch.load('bf16_case_gpu.pt')
        yn, yg = dn['y_npu'], dg['y_gpu']
        nb = yn.view(torch.uint16)
        gb = yg.view(torch.uint16)
        bitwise_same = torch.equal(nb, gb)
        print(f"[compare] NPU vs GPU 逐位一致: {bitwise_same}")
        if not bitwise_same:
            bad = (nb != gb).nonzero()
            nan_payload, numeric = [], []
            for idx in bad:
                i = tuple(idx.tolist())
                a, b = yn[i].item(), yg[i].item()
                if torch.isnan(torch.tensor(a)) and torch.isnan(torch.tensor(b)):
                    nan_payload.append(i)
                else:
                    numeric.append((i, a, b))
            print(f"  NaN payload 差异（两侧均为 NaN，语义相等）: {len(nan_payload)} 个: {nan_payload[:12]}")
            print(f"  真实数值差异: {len(numeric)} 个:")
            for i, a, b in numeric:
                print(f"    {i}: npu={a} gpu={b} ref={dn['ref'][i].item()}")
            r32n, r32g = yn.to(torch.float32), yg.to(torch.float32)
            sem = torch.isclose(r32n, r32g, rtol=RTOL, atol=ATOL, equal_nan=True)
            print(f"  NPU vs GPU 语义一致（isclose rtol={RTOL}）: {sem.all().item()}")


if __name__ == '__main__':
    main()

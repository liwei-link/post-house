# bf16 cumprod 2D (267,32) dim=1 — NPU vs GPU 对齐检查

复现 NPU cumprod-simt 分支上 2 个 bf16 失败用例（Triton GPU 关联序 vs torch 的 bf16 溢出边界舍入分歧），
验证 NPU 新版实现与 Triton GPU 是否逐位（0 ULP）对齐。

- `bf16_case_npu.pt` — NPU 侧固化数据：x（套件 seed=20 输入，含 5% inf/nan + 10% 极值）、y_npu、CPU 参考
- `bf16_gpu_check.py` — 三模式脚本（自包含，内核源码内联）：
  - `npu-dump`：NPU 上生成/运行/固化（已在 NPU 环境执行过，产物即 pt 文件）
  - `gpu-run`：GPU 上加载 pt 的 x 逐字节复现输入，运行 Triton GPU，产出 `bf16_case_gpu.pt`，打印 GPU vs torch(rtol=5e-3) 失配位置
  - `compare`：NPU y 与 GPU y 按位视图（uint16）逐位对比（0-ULP 验收）

NPU 已知失败签名（3/8544，双向溢出边界分歧）：
  (12,3): kernel=-inf      ref=-1.7014118346046923e+38
  (13,6): kernel= 1.8077500742674856e+38  ref=inf
  (16,19): kernel=-3.3230699894622897e+38  ref=-inf

GPU 环境步骤：
  python bf16_gpu_check.py gpu-run    # 需 NVIDIA triton
  python bf16_gpu_check.py compare    # 拷回 bf16_case_gpu.pt 后执行

判读：GPU 对 torch 在同样 (12,3)/(13,6)/(16,19) 失配 → 套件 2 个 bf16 失败为 GPU 对齐的固有语义；
compare 逐位一致 → NPU 新版实现达成与 Triton GPU 0-ULP 对齐。

## 实测结论（2026-12-10，NPU 950PR vs NVIDIA GPU）

- GPU 自己也对 torch 失配 1/8544：(16,19) Triton GPU 顺序 = -3.3230699e+38（有限），torch = -inf；NPU 在该位置与 GPU 逐位一致
- NPU vs GPU 逐位：8533/8544 一致（99.87%）
  - 9 个 NaN payload 差异（两侧均 NaN，语义相等）：(7,0)(19,0)(102,0)(116,0)(170,0)(181,0)(199,0)(208,0)(238,0)
  - 2 个真实数值差异（溢出边界、方向相反）：(12,3) npu=-inf / gpu=-1.7014e+38；(13,6) npu=+1.8078e+38 / gpu=inf（torch 与 GPU 同值）
- 语义一致率（NaN 视同 + isclose rtol=5e-3）：8542/8544 = 99.98%
- 定性：2 个边界差异源于本实现 HS 配对树与 Triton GPU scan 内部乘法配对顺序的微观不同（中间积恰落在 bf16 max 舍入阈值）；整体分段+树形关联序已对齐

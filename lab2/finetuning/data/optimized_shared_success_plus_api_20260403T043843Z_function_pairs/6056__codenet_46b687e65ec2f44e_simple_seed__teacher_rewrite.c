/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6056
 * Dataset record id: teacher::codenet_46b687e65ec2f44e_simple_seed::whitelist_strict_v1
 * sample_id: codenet_46b687e65ec2f44e_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
double codenet_simple_seed_fp_v1_simple_seed(int n, const int *restrict p, const double *restrict mp, double *restrict v_out)
{
    v_out[0] = 0.0;
    for (int i = 0; i < n; i++) {
        v_out[i + 1] = v_out[i] + mp[p[i]];
    }

    double ans = 0.0;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(
    int n,
    const int *restrict p,
    const double *restrict mp,
    double *restrict v_out)
{
    if (n < 0) return 0.0;

    v_out[0] = 0.0;
    if (n == 0) return 0.0;

    double acc = 0.0;
    int i = 0;

    // 临时缓冲：一块数据的偏移和 gather 结果
    // 大小不需要很大，按块处理即可
    enum { BUF_CAP = 256 };
    uint64_t off_buf[BUF_CAP];
    double   val_buf[BUF_CAP];

    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        if (vl > BUF_CAP) vl = BUF_CAP;

        // 先把下标转成字节偏移：offset = p[i + k] * sizeof(double)
        // 这里保守起见先标量生成 offset，再交给 RVV 做 indexed load
        // 这样避免不同 intrinsic 版本下的宽化/重解释差异。
        for (size_t k = 0; k < vl; ++k) {
            off_buf[k] = (uint64_t)(uint32_t)p[i + (int)k] * (uint64_t)sizeof(double);
        }

        // RVV: 加载 offset 向量
        vuint64m1_t voff = __riscv_vle64_v_u64m1(off_buf, vl);

        // RVV: ordered indexed load，按字节偏移从 mp 中取 double
        // 官方自动生成测试里存在这个原型：
        // __riscv_vloxei64_v_f64m1(const double *rs1, vuint64m1_t rs2, size_t vl)
        vfloat64m1_t vval = __riscv_vloxei64_v_f64m1(mp, voff, vl);

        // 存回临时缓冲，随后做块内前缀和
        __riscv_vse64_v_f64m1(val_buf, vval, vl);

        // 块内 carry：保持与原实现完全一致的语义
        for (size_t k = 0; k < vl; ++k) {
            acc += val_buf[k];
            v_out[i + 1 + (int)k] = acc;
        }

        i += (int)vl;
    }

    return 0.0;
}

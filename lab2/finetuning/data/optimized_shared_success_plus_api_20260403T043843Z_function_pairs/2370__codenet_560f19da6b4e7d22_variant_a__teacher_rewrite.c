/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2370
 * Dataset record id: teacher::codenet_560f19da6b4e7d22_variant_a::grounded_direct_v1
 * sample_id: codenet_560f19da6b4e7d22_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int summarize_path_counts_stride(const int *blocked, int m, int n, int stride, int *dp)
{
    if (!blocked || !dp || m <= 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    dp[0] = blocked[0] ? 0 : 1;
    for (int col = 1; col < n; ++col) {
        dp[col] = blocked[col] ? 0 : dp[col - 1];
    }

    for (int row = 1; row < m; ++row) {
        int base = row * n;
        if (blocked[base]) {
            dp[0] = 0;
        }

        for (int col = 1; col < n; ++col) {
            int idx = base + col;
            if (blocked[idx]) {
                dp[col] = 0;
            } else {
                long long ways = (long long)dp[col] + (long long)dp[col - 1];
                dp[col] = ways > 2147483647LL ? 2147483647 : (int)ways;
            }
        }
    }

    long long reduced = 0;
    for (int col = 0; col < n; col += stride) {
        if (dp[col] > 0) {
            reduced += dp[col];
        }
    }

    if (reduced > 2147483647LL) {
        reduced = 2147483647LL;
    }
    return (int)reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_path_counts_stride(const int *blocked, int m, int n, int stride, int *dp)
{
    if (!blocked || !dp || m <= 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    dp[0] = blocked[0] ? 0 : 1;
    for (int col = 1; col < n; ++col) {
        dp[col] = blocked[col] ? 0 : dp[col - 1];
    }

    for (int row = 1; row < m; ++row) {
        int base = row * n;
        if (blocked[base]) {
            dp[0] = 0;
        }

        for (int col = 1; col < n; ++col) {
            int idx = base + col;
            if (blocked[idx]) {
                dp[col] = 0;
            } else {
                long long ways = (long long)dp[col] + (long long)dp[col - 1];
                dp[col] = ways > 2147483647LL ? 2147483647 : (int)ways;
            }
        }
    }

    const size_t n_sz = (size_t)n;
    const size_t stride_sz = (size_t)stride;
    const size_t count = (n_sz + stride_sz - 1) / stride_sz;

    size_t vlmax = __riscv_vsetvl_e64m1(count);
    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

    const ptrdiff_t stride_bytes = (ptrdiff_t)(stride_sz * sizeof(int32_t));

    size_t i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1(count - i);

        const int32_t *base = (const int32_t *)dp + i * stride_sz;
        vint32m1_t vdp = (stride == 1) ? __riscv_vle32_v_i32m1(base, vl)
                                       : __riscv_vlse32_v_i32m1(base, stride_bytes, vl);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vdp, 0, vl);
        vint32m1_t vdp_pos = __riscv_vmerge_vxm_i32m1(vdp, 0, mpos, vl);

        vint64m2_t vdp_w = __riscv_vsext_vf2_i64m2(vdp_pos, vl);
        vsum = __riscv_vadd_vv_i64m1(vsum, __riscv_vlmul_trunc_v_i64m2_i64m1(vdp_w), vl);

        i += vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vlmax);
    long long reduced = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    if (reduced > 2147483647LL) {
        reduced = 2147483647LL;
    }
    return (int)reduced;
}

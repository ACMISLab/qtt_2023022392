/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6006
 * Dataset record id: teacher::codenet_271ad268de86219d_simple_seed::whitelist_strict_v1
 * sample_id: codenet_271ad268de86219d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
long long count_paths_simple(int y, int x, const int *f, long long *dp) {
    if (y <= 0 || x <= 0) return 0;
    int cols = x + 1;
    int total = (y + 1) * cols;

    for (int k = 0; k < total; ++k) dp[k] = 0;
    dp[0] = 1;

    for (int i = 0; i < y; ++i) {
        for (int j = 0; j < x; ++j) {
            long long cur = dp[i * cols + j];
            if (!f[(i + 1) * cols + j]) dp[(i + 1) * cols + j] += cur;
            if (!f[i * cols + (j + 1)]) dp[i * cols + (j + 1)] += cur;
        }
    }

    return dp[(y - 1) * cols + (x - 1)];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_paths_simple(int y, int x, const int *f, long long *dp)
{
    if (y <= 0 || x <= 0) return 0;
    int cols = x + 1;
    int total = (y + 1) * cols;

    int64_t *dp64 = (int64_t *)(void *)dp;
    for (size_t k = 0; k < (size_t)total;) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)total - k);
        vint64m2_t vz = __riscv_vmv_v_x_i64m2((int64_t)0, vl);
        __riscv_vse64_v_i64m2(dp64 + k, vz, vl);
        k += vl;
    }
    dp[0] = 1;

    for (int i = 0; i < y; ++i) {
        long long *row = dp + i * cols;

        for (int j = 0; j < x; ++j) {
            long long cur = row[j];
            if (cur == 0) continue;
            if (!f[i * cols + (j + 1)]) row[j + 1] += cur;
        }

        long long *down = dp + (i + 1) * cols;
        const int32_t *fdown = (const int32_t *)(const void *)(f + (i + 1) * cols);
        for (size_t j = 0; j < (size_t)x;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)x - j);
            vint32m1_t vf = __riscv_vle32_v_i32m1(fdown + j, vl);
            vbool32_t m_open = __riscv_vmseq_vx_i32m1_b32(vf, 0, vl);

            const int64_t *r64 = (const int64_t *)(const void *)(row + j);
            int64_t *d64 = (int64_t *)(void *)(down + j);
            vint64m2_t vrow = __riscv_vle64_v_i64m2(r64, vl);
            vint64m2_t vdown = __riscv_vle64_v_i64m2(d64, vl);
            vint64m2_t vres = __riscv_vadd_vv_i64m2(vdown, vrow, vl);
            vint64m2_t vout = __riscv_vmerge_vvm_i64m2(vdown, vres, m_open, vl);
            __riscv_vse64_v_i64m2(d64, vout, vl);

            j += vl;
        }
    }

    return dp[(y - 1) * cols + (x - 1)];
}

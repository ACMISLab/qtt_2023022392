/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5403
 * Dataset record id: teacher::codenet_d6f3e0c7e9efde12_simple_seed::grounded_direct_v1
 * sample_id: codenet_d6f3e0c7e9efde12_simple_seed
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
int count_paths_simple(int y, int x, const unsigned char *f, int *dp) {
    if (y <= 0 || x <= 0) return 0;

    int n = y * x;
    for (int i = 0; i < n; ++i) dp[i] = 0;

    if (f[0]) return 0;
    dp[0] = 1;

    for (int i = 0; i < y; ++i) {
        for (int j = 0; j < x; ++j) {
            int cur = dp[i * x + j];
            if (i + 1 < y && !f[(i + 1) * x + j]) dp[(i + 1) * x + j] += cur;
            if (j + 1 < x && !f[i * x + (j + 1)]) dp[i * x + (j + 1)] += cur;
        }
    }

    return dp[(y - 1) * x + (x - 1)];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_paths_simple(int y, int x, const unsigned char *f, int *dp)
{
    if (y <= 0 || x <= 0) return 0;

    int n = y * x;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)dp + i, v0, vl);
        i += (int)vl;
    }

    if (f[0]) return 0;
    dp[0] = 1;

    for (int i = 0; i < y; ++i) {
        int *row_dp = dp + (size_t)i * (size_t)x;
        const unsigned char *row_f = f + (size_t)i * (size_t)x;

        for (int j = 0; j + 1 < x; ++j) {
            int cur = row_dp[j];
            if (!row_f[j + 1]) row_dp[j + 1] += cur;
        }

        if (i + 1 < y) {
            int *down_dp = dp + (size_t)(i + 1) * (size_t)x;
            const unsigned char *down_f = f + (size_t)(i + 1) * (size_t)x;

            size_t idx = 0;
            while (idx < (size_t)x) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)x - idx);

                vint32m4_t vcur = __riscv_vle32_v_i32m4((const int32_t *)(row_dp + idx), vl);
                vint32m4_t vdown = __riscv_vle32_v_i32m4((const int32_t *)(down_dp + idx), vl);

                __riscv_vsetvl_e8m1(vl);
                vuint8m1_t vflag = __riscv_vle8_v_u8m1((const uint8_t *)(down_f + idx), vl);
                vbool8_t m_ok = __riscv_vmseq_vx_u8m1_b8(vflag, 0, vl);

                __riscv_vsetvl_e32m4(vl);
                vdown = __riscv_vadd_vv_i32m4_m(m_ok, vdown, vcur, vl);
                __riscv_vse32_v_i32m4((int32_t *)(down_dp + idx), vdown, vl);

                idx += vl;
            }
        }
    }

    return dp[(y - 1) * x + (x - 1)];
}

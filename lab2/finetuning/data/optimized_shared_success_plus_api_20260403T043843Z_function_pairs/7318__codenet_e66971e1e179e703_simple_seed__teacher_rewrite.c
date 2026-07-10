/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7318
 * Dataset record id: teacher::codenet_e66971e1e179e703_simple_seed::grounded_direct_v1
 * sample_id: codenet_e66971e1e179e703_simple_seed
 * split: test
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
void simple_seed_transform(int a, int b, const int *x, const int *y, int *dp) {
    for (int m = 0; m < a; ++m) {
        if (y[m] == 1) {
            for (int c = 0; c < b; ++c) {
                int idx = m * b + c;
                if (x[idx] == 0) {
                    dp[idx] = 1;
                } else if (x[idx] == 1) {
                    dp[idx] = 0;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_transform(int a, int b, const int *x, const int *y, int *dp)
{
    const int32_t *x32 = (const int32_t *)x;
    const int32_t *y32 = (const int32_t *)y;
    int32_t *dp32 = (int32_t *)dp;

    for (int m = 0; m < a; ++m) {
        if (y32[m] != 1) {
            continue;
        }

        int row_base = m * b;
        for (int c = 0; c < b; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(b - c));

            const int32_t *xptr = x32 + row_base + c;
            int32_t *dpptr = dp32 + row_base + c;

            vint32m1_t vx = __riscv_vle32_v_i32m1(xptr, vl);
            vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(vx, 0, vl);
            vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(vx, 1, vl);
            vbool32_t m01 = __riscv_vmor_mm_b32(m0, m1, vl);

            vint32m1_t vnegx = __riscv_vmul_vx_i32m1(vx, (int32_t)-1, vl);
            vint32m1_t vout = __riscv_vadd_vx_i32m1(vnegx, (int32_t)1, vl);
            __riscv_vse32_v_i32m1_m(m01, dpptr, vout, vl);

            c += (int)vl;
        }
    }
}

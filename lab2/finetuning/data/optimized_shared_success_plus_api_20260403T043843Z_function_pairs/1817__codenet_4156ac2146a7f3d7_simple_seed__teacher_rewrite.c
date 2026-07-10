/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1817
 * Dataset record id: teacher::codenet_4156ac2146a7f3d7_simple_seed::grounded_direct_v1
 * sample_id: codenet_4156ac2146a7f3d7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int evaluate_columns_with_flip(const int *A, int R, int C, unsigned int flip) {
    int ans = 0;
    for (int x = 0; x < C; ++x) {
        int res = 0;
        for (int y = 0; y < R; ++y) {
            int v = A[y * C + x];
            if ((flip >> y) & 1U) v = 1 - v;
            res += v;
        }
        ans += (res > (R - res)) ? res : (R - res);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_columns_with_flip(const int *A, int R, int C, unsigned int flip)
{
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int x = 0;
    while (x < C) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - x));
        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

        for (int y = 0; y < R; ++y) {
            const int32_t *rowp = (const int32_t *)(A + (size_t)y * (size_t)C + (size_t)x);
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            if (((flip >> y) & 1U) != 0U) {
                v = __riscv_vmul_vx_i32m1(v, -1, vl);
                v = __riscv_vadd_vx_i32m1(v, 1, vl);
            }
            acc = __riscv_vadd_vv_i32m1(acc, v, vl);
        }

        vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vl);
        vint32m1_t other = __riscv_vsub_vv_i32m1(vR, acc, vl);
        vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(acc, other, vl);
        vint32m1_t vmax = __riscv_vmerge_vvm_i32m1(other, acc, m, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmax, vl);

        x += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

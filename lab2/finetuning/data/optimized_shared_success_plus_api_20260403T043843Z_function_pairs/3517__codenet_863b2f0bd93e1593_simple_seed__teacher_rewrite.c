/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3517
 * Dataset record id: teacher::codenet_863b2f0bd93e1593_simple_seed::grounded_direct_v1
 * sample_id: codenet_863b2f0bd93e1593_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int column_majority_sum(const int *a, int r, int c) {
    int sum = 0;
    for (int i = 0; i < c; ++i) {
        int diff = 0;
        for (int j = 0; j < r; ++j) {
            diff += (*(a + j * c + i) != 0) ? 1 : -1;
        }
        diff = (diff < 0) ? -diff : diff;
        sum += (r + diff) / 2;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_sum(const int *a, int r, int c)
{
    int sum = 0;
    const int32_t *a32 = (const int32_t *)a;

    for (int i = 0; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t diff_v = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t neg1_v = __riscv_vmv_v_x_i32m1(-1, vl);

        for (int j = 0; j < r; ++j) {
            const int32_t *row = a32 + (size_t)j * (size_t)c + (size_t)i;
            vint32m1_t x = __riscv_vle32_v_i32m1(row, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(x, 0, vl);
            vint32m1_t delta = __riscv_vmerge_vxm_i32m1(neg1_v, 1, nz, vl);
            diff_v = __riscv_vadd_vv_i32m1(diff_v, delta, vl);
        }

        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(diff_v, 0, vl);
        vint32m1_t neg_diff = __riscv_vneg_v_i32m1(diff_v, vl);
        vint32m1_t abs_v = __riscv_vmerge_vvm_i32m1(diff_v, neg_diff, neg, vl);
        vint32m1_t rplus = __riscv_vadd_vx_i32m1(abs_v, r, vl);
        vint32m1_t contrib = __riscv_vsra_vx_i32m1(rplus, 1, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(contrib, __riscv_vmv_v_x_i32m1(0, vl), vl);
        sum += (int)__riscv_vmv_x_s_i32m1_i32(red);

        i += (int)vl;
    }

    return sum;
}

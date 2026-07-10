/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5150
 * Dataset record id: teacher::codenet_cb703df8a3d97051_simple_seed::grounded_direct_v1
 * sample_id: codenet_cb703df8a3d97051_simple_seed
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
int mark_segment_and_update_score(int *restrict row, int j, int k, int x, int score) {
    --k;
    if (k - j >= 2) {
        score += (k - j + 1) * x;
        while (k >= j) {
            row[k] = -1;
            --k;
        }
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_segment_and_update_score(int *restrict row, int j, int k, int x, int score)
{
    --k;
    if (k - j >= 2) {
        int len = k - j + 1;
        score += len * x;

        int *p = row + j;
        while (len > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)len);
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1((int32_t *)p, vneg1, vl);
            p += vl;
            len -= (int)vl;
        }
    }
    return score;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0675
 * Dataset record id: teacher::codenet_07598bdafc6a07d1_simple_seed::grounded_direct_v1
 * sample_id: codenet_07598bdafc6a07d1_simple_seed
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
int consume_backward_nonzero_segment(int *restrict row, int li, int i) {
    int score = 0;
    if (i - li >= 2) {
        for (int j = i; j >= li && row[j]; --j) {
            score += row[j];
            row[j] = 0;
        }
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int consume_backward_nonzero_segment(int *restrict row, int li, int i)
{
    int score = 0;

    if (i - li >= 2) {
        int j = i;
        while (j >= li && row[j] != 0) {
            --j;
        }

        int start = j + 1;
        if (start <= i) {
            int32_t *p = (int32_t *)(row + start);
            size_t n = (size_t)(i - start + 1);
            size_t idx = 0;

            size_t vlmax = __riscv_vsetvl_e32m1(n);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (idx < n) {
                size_t vl = __riscv_vsetvl_e32m1(n - idx);
                vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(p + idx, vzero, vl);

                idx += vl;
            }

            vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(vsum, acc0, vlmax);
            int32_t sum_lane0 = 0;
            size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
            __riscv_vse32_v_i32m1(&sum_lane0, sumv, vl1);
            score += (int)sum_lane0;
        }
    }

    return score;
}

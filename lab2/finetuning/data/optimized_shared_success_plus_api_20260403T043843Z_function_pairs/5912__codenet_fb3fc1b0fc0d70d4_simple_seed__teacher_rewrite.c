/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5912
 * Dataset record id: teacher::codenet_fb3fc1b0fc0d70d4_simple_seed::grounded_direct_v1
 * sample_id: codenet_fb3fc1b0fc0d70d4_simple_seed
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
void update_dp_odd(int LIM, const int *restrict tet, int *restrict dp_odd)
{
    for (int j = 0; j < LIM; ++j) {
        for (int i = 1; j + tet[i] < LIM; ++i) {
            int idx = j + tet[i];
            int candidate = dp_odd[j] + 1;
            int current = dp_odd[idx];
            int take = (current > candidate) && (tet[i] % 2 == 1);
            dp_odd[idx] = take ? candidate : current;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_dp_odd(int LIM, const int *restrict tet, int *restrict dp_odd)
{
    if (LIM <= 0) return;

    for (int i = 1;; ++i) {
        int d = tet[i];
        if (d >= LIM) break;
        if ((d & 1) == 0) continue;

        int j = 0;
        int limit = LIM - d;
        while (j < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - j));

            vint32m1_t v_src = __riscv_vle32_v_i32m1((const int32_t *)(dp_odd + j), vl);
            vint32m1_t v_cand = __riscv_vadd_vx_i32m1(v_src, 1, vl);
            vint32m1_t v_dst = __riscv_vle32_v_i32m1((const int32_t *)(dp_odd + j + d), vl);
            vint32m1_t v_out = __riscv_vmin_vv_i32m1(v_dst, v_cand, vl);

            __riscv_vse32_v_i32m1((int32_t *)(dp_odd + j + d), v_out, vl);
            j += (int)vl;
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0862
 * Dataset record id: teacher::codenet_15414913a2a8f0a0_simple_seed::grounded_direct_v1
 * sample_id: codenet_15414913a2a8f0a0_simple_seed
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
int simple_seed_update(int w, int n, int *restrict odd0, int *restrict odd1) {
    for (int i = 1; i <= w; ++i) {
        int *curr = (i & 1) ? odd1 : odd0;
        int *prev = (i & 1) ? odd0 : odd1;
        int t = i * (i + 1) * (i + 2) / 6;
        int force_copy = ((t & 1) == 0);

        for (int j = 1; j <= n; ++j) {
            int from_prev = prev[j];
            int can_take = (!force_copy) && (j >= t);
            int from_take = can_take ? (curr[j - t] + 1) : from_prev;
            curr[j] = can_take ? (from_prev < from_take ? from_prev : from_take) : from_prev;
        }
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_update(int w, int n, int *restrict odd0, int *restrict odd1)
{
    for (int i = 1; i <= w; ++i) {
        int *curr = (i & 1) ? odd1 : odd0;
        int *prev = (i & 1) ? odd0 : odd1;
        int t = i * (i + 1) * (i + 2) / 6;
        int force_copy = ((t & 1) == 0);

        if (force_copy || t <= 0 || t > n) {
            for (int j = 1; j <= n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j + 1));
                vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(prev + j), vl);
                __riscv_vse32_v_i32m1((int32_t *)(curr + j), vp, vl);
                j += (int)vl;
            }
            continue;
        }

        if (t == 1) {
            for (int j = 1; j <= n; ++j) {
                int from_prev = prev[j];
                int from_take = curr[j - 1] + 1;
                curr[j] = (from_prev < from_take) ? from_prev : from_take;
            }
            continue;
        }

        int j = 1;
        int copy_end = t - 1;
        if (copy_end > n) copy_end = n;
        for (; j <= copy_end; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(copy_end - j + 1));
            vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(prev + j), vl);
            __riscv_vse32_v_i32m1((int32_t *)(curr + j), vp, vl);
            j += (int)vl;
        }

        for (; j <= n; ) {
            size_t avl = (size_t)(n - j + 1);
            size_t tlim = (size_t)t;
            if (avl > tlim) avl = tlim;
            size_t vl = __riscv_vsetvl_e32m1(avl);

            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prev + j), vl);
            vint32m1_t vtake_src = __riscv_vle32_v_i32m1((const int32_t *)(curr + (j - t)), vl);
            vint32m1_t vtake = __riscv_vadd_vx_i32m1(vtake_src, 1, vl);

            vint32m1_t vout = __riscv_vmin_vv_i32m1(vprev, vtake, vl);
            __riscv_vse32_v_i32m1((int32_t *)(curr + j), vout, vl);

            j += (int)vl;
        }
    }
    return 1;
}

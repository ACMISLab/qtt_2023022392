/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0927
 * Dataset record id: teacher::codenet_1bfe2b9b9f66b8e0_simple_seed::grounded_direct_v1
 * sample_id: codenet_1bfe2b9b9f66b8e0_simple_seed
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
void simple_seed(int *restrict dp2, int *restrict tmp, int *restrict cnt) {
    int t = *tmp;
    int c = *cnt + 1;

    if ((t & 1) != 0) {
        dp2[t] = 1;
    }

    for (int i = 1; i <= c; ++i) {
        t += i;
    }

    *tmp = t;
    *cnt = c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *restrict dp2, int *restrict tmp, int *restrict cnt)
{
    int t = *tmp;
    int c = *cnt + 1;

    if ((t & 1) != 0) {
        dp2[t] = 1;
    }

    if (c > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
        vuint32m1_t vsum = __riscv_vmv_v_x_u32m1(0, vlmax);

        uint32_t next_i = 1;
        int remaining = c;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t v = __riscv_vadd_vx_u32m1(vid, next_i, vl);
            vsum = __riscv_vadd_vv_u32m1_tu(vsum, vsum, v, vl);
            next_i += (uint32_t)vl;
            remaining -= (int)vl;
        }

        vuint32m1_t red =
            __riscv_vredsum_vs_u32m1_u32m1(vsum, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
        t += (int)__riscv_vmv_x_s_u32m1_u32(red);
    }

    *tmp = t;
    *cnt = c;
}

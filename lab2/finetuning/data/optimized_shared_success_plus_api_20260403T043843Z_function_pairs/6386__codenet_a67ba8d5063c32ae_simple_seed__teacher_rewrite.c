/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6386
 * Dataset record id: teacher::codenet_a67ba8d5063c32ae_simple_seed::skeleton_first_v1
 * sample_id: codenet_a67ba8d5063c32ae_simple_seed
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
int simple_seed_majority_sum(const int *maze, int R, int C) {
    int result = 0;
    for (int i = 0; i < R; i++) {
        int upnum = 0;
        for (int j = 0; j < C; j++) {
            upnum += (maze[j * R + i] != 0);
        }
        int downnum = C - upnum;
        result += (upnum > downnum) ? upnum : downnum;
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_majority_sum(const int *maze, int R, int C)
{
    if (R <= 0 || C <= 0) return 0;

    int result = 0;

    const int32_t *maze32 = (const int32_t *)maze;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)C);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const ptrdiff_t stride_bytes = (ptrdiff_t)R * (ptrdiff_t)sizeof(int32_t);

    for (int i = 0; i < R; i++) {
        const int32_t *p = maze32 + i;
        int remaining = C;

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (remaining > 0) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            const vint32m1_t v = __riscv_vlse32_v_i32m1(p, stride_bytes, vl);
            const vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            const vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, nz, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, inc, vl);

            p += (ptrdiff_t)vl * (ptrdiff_t)R;
            remaining -= (int)vl;
        }

        const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        const int upnum = (int)__riscv_vmv_x_s_i32m1_i32(red);
        const int downnum = C - upnum;
        result += (upnum > downnum) ? upnum : downnum;
    }

    return result;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2832
 * Dataset record id: teacher::codenet_67f01e4543336fd1_simple_seed::grounded_direct_v1
 * sample_id: codenet_67f01e4543336fd1_simple_seed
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
void find_cur_max(int r, int c, const int *col_on, int *cur_on, int *max_on) {
    for (int j = 0; j < c; ++j) {
        if (r - col_on[j] > col_on[j]) {
            *cur_on += r - 2 * col_on[j];
        }
    }
    if (*cur_on > *max_on) {
        *max_on = *cur_on;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void find_cur_max(int r, int c, const int *col_on, int *cur_on, int *max_on)
{
    int cur = *cur_on;
    size_t n = (c > 0) ? (size_t)c : 0;
    int32_t r32 = (int32_t)r;

    int32_t add = 0;
    if (n) {
        const int32_t *p = (const int32_t *)col_on;

        size_t vlmax = __riscv_vsetvl_e32m1(n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t idx = 0;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - idx);

            vint32m1_t vcol = __riscv_vle32_v_i32m1(p + idx, vl);
            vint32m1_t vdelta =
                __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(vcol, (int32_t)-2, vl),
                                     r32, vl);
            vint32m1_t vpos = __riscv_vmax_vx_i32m1(vdelta, 0, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vpos, vl);

            idx += vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        add = __riscv_vmv_x_s_i32m1_i32(vsum);
    }

    cur += (int)add;
    *cur_on = cur;
    if (cur > *max_on) *max_on = cur;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6375
 * Dataset record id: teacher::codenet_91177c05d54a6cb4_simple_seed::skeleton_first_v1
 * sample_id: codenet_91177c05d54a6cb4_simple_seed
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
void reverse_row(int m, int s[][m + 1], int row) {
    for (int i = 1; i <= m; ++i) {
        if (s[row][i] == 0) {
            s[row][i] = 1;
        } else {
            s[row][i] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reverse_row(int m, int s[][m + 1], int row)
{
    int *p = &s[row][1];
    size_t n = (size_t)m;
    size_t idx = 0;

    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - idx);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(p + idx), vl);
        vbool32_t is_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t out = __riscv_vmerge_vxm_i32m1(vzero, 1, is_zero, vl);
        __riscv_vse32_v_i32m1((int32_t *)(p + idx), out, vl);
        idx += vl;
    }
}

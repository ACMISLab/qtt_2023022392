/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5071
 * Dataset record id: teacher::codenet_c71e2591d21844fa_simple_seed::grounded_direct_v1
 * sample_id: codenet_c71e2591d21844fa_simple_seed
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
void apply_streak_zero(int *restrict row, int j, int renzoku, int def, int *restrict ans, int *restrict flag) {
    if (renzoku >= 3) {
        *flag = 1;
        *ans += def * renzoku;
        for (int k = j; k < j + renzoku; ++k) {
            row[k] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_streak_zero(int *restrict row, int j, int renzoku, int def, int *restrict ans, int *restrict flag)
{
    if (renzoku >= 3) {
        *flag = 1;
        *ans += def * renzoku;

        int32_t *dst = (int32_t *)(row + j);
        size_t remaining = (size_t)renzoku;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst, vzero, vl);
            dst += vl;
            remaining -= vl;
        }
    }
}

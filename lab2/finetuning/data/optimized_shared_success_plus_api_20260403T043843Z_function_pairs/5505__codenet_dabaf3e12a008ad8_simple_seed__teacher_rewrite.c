/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5505
 * Dataset record id: teacher::codenet_dabaf3e12a008ad8_simple_seed::grounded_direct_v1
 * sample_id: codenet_dabaf3e12a008ad8_simple_seed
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
long long apply_segment_rule(int *restrict stone_row, int i, int j, int t, long long res) {
    if (j - i >= 3) {
        int len = j - i;
        res += (long long)len * t;
        for (int k = i; k < j; ++k) {
            stone_row[k] = 0;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long apply_segment_rule(int *restrict stone_row, int i, int j, int t, long long res)
{
    if (j - i >= 3) {
        int len = j - i;
        res += (long long)len * (long long)t;

        int k = 0;
        int32_t *base = (int32_t *)(stone_row + i);
        while (k < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - k));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(base + k, vzero, vl);
            k += (int)vl;
        }
    }
    return res;
}

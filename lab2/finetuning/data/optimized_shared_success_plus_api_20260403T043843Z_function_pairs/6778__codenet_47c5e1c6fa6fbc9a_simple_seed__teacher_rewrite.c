/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6778
 * Dataset record id: teacher::codenet_47c5e1c6fa6fbc9a_simple_seed::grounded_direct_v1
 * sample_id: codenet_47c5e1c6fa6fbc9a_simple_seed
 * split: val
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
void apply_segment(int *restrict map, int width, int *restrict X, int *restrict Y, int l, char d) {
    if (d == 'S') {
        *Y += l;
    }
    if (d == 'W') {
        int base = (*Y) * width;
        int x0 = *X;
        for (int i = 0; i <= l; ++i) {
            map[base + (x0 - i)] = 1;
        }
        *X = x0 - l;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_segment(int *restrict map, int width, int *restrict X, int *restrict Y, int l, char d)
{
    if (d == 'S') {
        *Y += l;
    }
    if (d == 'W') {
        int base = (*Y) * width;
        int x0 = *X;

        if (l >= 0) {
            int *start = map + base + (x0 - l);
            int n = l + 1;
            int *p = start;
            while (n > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)n);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vse32_v_i32m1((int32_t *)p, vone, vl);
                p += (int)vl;
                n -= (int)vl;
            }
        }

        *X = x0 - l;
    }
}

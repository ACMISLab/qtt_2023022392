/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5576
 * Dataset record id: teacher::codenet_df0cdaf7dad91082_simple_seed::grounded_direct_v1
 * sample_id: codenet_df0cdaf7dad91082_simple_seed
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
void check(char d, int l, int *restrict map, int width, int x, int *restrict y) {
    if (d == 'N') {
        int y0 = *y;
        for (int i = 0; i <= l; ++i) {
            map[(y0 + i) * width + x] = 1;
        }
        *y = y0 + l;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void check(char d, int l, int *restrict map, int width, int x, int *restrict y)
{
    if (d != 'N') return;

    int y0 = *y;

    if (l >= 0) {
        int n = l + 1;
        int32_t *base = (int32_t *)map + (long)y0 * (long)width + x;

        if (width == 1) {
            for (int i = 0; i < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vse32_v_i32m1(base + i, vone, vl);
                i += (int)vl;
            }
        } else {
            long stride_bytes = (long)width * (long)sizeof(int32_t);
            for (int i = 0; i < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vsse32_v_i32m1(base + (long)i * (long)width, stride_bytes, vone, vl);
                i += (int)vl;
            }
        }
    }

    *y = y0 + l;
}

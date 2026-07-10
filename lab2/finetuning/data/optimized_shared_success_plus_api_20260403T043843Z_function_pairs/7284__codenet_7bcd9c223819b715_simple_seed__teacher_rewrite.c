/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7284
 * Dataset record id: teacher::codenet_7bcd9c223819b715_simple_seed::grounded_direct_v1
 * sample_id: codenet_7bcd9c223819b715_simple_seed
 * split: test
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
void flip_rows_by_bits(int *senbeis, int r, int c, const char *bin_raw_string) {
    for (int i = 0; i < r; i++) {
        if (bin_raw_string[i] == '1') {
            for (int j = 0; j < c; j++) {
                senbeis[i * c + j] = 1 - senbeis[i * c + j];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void flip_rows_by_bits(int *senbeis, int r, int c, const char *bin_raw_string)
{
    if (r <= 0 || c <= 0) return;

    for (int i = 0; i < r; i++) {
        if (bin_raw_string[i] != '1') continue;

        int *row = senbeis + (size_t)i * (size_t)c;

        int j = 0;
        while (j < c) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
            vint32m1_t vout = __riscv_vrsub_vx_i32m1(v, 1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row + j), vout, vl);
            j += (int)vl;
        }
    }
}

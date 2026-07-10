/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6324
 * Dataset record id: teacher::codenet_3b3ef944afc02d33_simple_seed::skeleton_first_v1
 * sample_id: codenet_3b3ef944afc02d33_simple_seed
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
void flip_rows_by_mask(int r, int c, const int *t, int *d) {
    for (int i = 0; i < r; i++) {
        if (t[i]) {
            for (int j = 0; j < c; j++) {
                d[i * c + j] = !d[i * c + j];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void flip_rows_by_mask(int r, int c, const int *t, int *d)
{
    if (r <= 0 || c <= 0) return;

    for (int i = 0; i < r; i++) {
        if (t[i]) {
            int *row_i = d + i * c;
            int j = 0;
            while (j < c) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_i + j), vl);
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
                vint32m1_t out = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(1, vl), 0, m, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row_i + j), out, vl);
                j += (int)vl;
            }
        }
    }
}

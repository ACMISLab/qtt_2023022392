/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4286
 * Dataset record id: teacher::codenet_a485789af80e8404_simple_seed::grounded_direct_v1
 * sample_id: codenet_a485789af80e8404_simple_seed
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
void backup_if_full(int R, int C, int count, int data[10][10000], int d[10][10000]) {
    if (count == R) {
        for (int i = 0; i < R; i++) {
            for (int j = 0; j < C; j++) {
                d[i][j] = data[i][j];
            }
        }
        for (int j = 0; j < C; j++) {
            data[0][j] = d[0][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void backup_if_full(int R, int C, int count, int data[10][10000], int d[10][10000])
{
    if (count == R) {
        for (int i = 0; i < R; i++) {
            int j = 0;
            while (j < C) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&data[i][j], vl);
                __riscv_vse32_v_i32m1((int32_t *)&d[i][j], v, vl);
                j += (int)vl;
            }
        }

        {
            int j = 0;
            while (j < C) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&d[0][j], vl);
                __riscv_vse32_v_i32m1((int32_t *)&data[0][j], v, vl);
                j += (int)vl;
            }
        }
    }
}

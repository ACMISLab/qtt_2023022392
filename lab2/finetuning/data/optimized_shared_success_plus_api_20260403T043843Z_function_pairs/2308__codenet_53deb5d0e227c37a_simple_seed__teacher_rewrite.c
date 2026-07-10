/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2308
 * Dataset record id: teacher::codenet_53deb5d0e227c37a_simple_seed::grounded_direct_v1
 * sample_id: codenet_53deb5d0e227c37a_simple_seed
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
void init(int map[restrict static 30][30], int *restrict N, int *restrict M, int *restrict get, int *restrict y, int *restrict x) {
    int *restrict p = &map[0][0];
    for (int i = 0; i < 900; ++i) {
        p[i] = 0;
    }
    *N = *M = *get = 0;
    *y = *x = 10;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int map[restrict static 30][30], int *restrict N, int *restrict M, int *restrict get, int *restrict y, int *restrict x) {
    int *restrict p = &map[0][0];

    int i = 0;
    while (i < 900) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(900 - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(p + i), vz, vl);
        i += (int)vl;
    }

    *N = 0;
    *M = 0;
    *get = 0;
    *y = 10;
    *x = 10;
}

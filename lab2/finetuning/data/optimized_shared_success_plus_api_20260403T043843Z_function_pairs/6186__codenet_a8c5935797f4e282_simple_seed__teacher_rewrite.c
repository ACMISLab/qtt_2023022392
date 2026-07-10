/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6186
 * Dataset record id: teacher::codenet_a8c5935797f4e282_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a8c5935797f4e282_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int evaluate_row_flip(int R, int C, int bd[R][C], int row) {
    int wholesum = 0;
    for (int j = 0; j < C; j++) bd[row][j] = !bd[row][j];
    for (int j = 0; j < C; j++) {
        int sum = 0;
        for (int i = 0; i < R; i++) sum += bd[i][j];
        wholesum += (sum > R - sum) ? sum : (R - sum);
    }
    return wholesum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_row_flip(int R, int C, int bd[R][C], int row)
{
    for (int j = 0; j < C; j++) bd[row][j] = !bd[row][j];

    if (R <= 0 || C <= 0) return 0;

    const int32_t *bd32 = (const int32_t *)(const void *)bd;
    const ptrdiff_t row_stride = (ptrdiff_t)C;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)C);
    vint32m1_t v_wholesum = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vlmax);

    int j = 0;
    while (j < C) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        const int32_t *p = bd32 + j;
        for (int i = 0; i < R; i++) {
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            p += row_stride;
        }

        vint32m1_t vother = __riscv_vsub_vv_i32m1(vR, vsum, vl);
        vint32m1_t vmaj = __riscv_vmax_vv_i32m1(vsum, vother, vl);
        v_wholesum = __riscv_vadd_vv_i32m1(v_wholesum, vmaj, vl);
        j += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(v_wholesum, vzero, vlmax);
    int wholesum = 0;
    __riscv_vse32_v_i32m1((int32_t *)&wholesum, vres, 1);

    return wholesum;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5572
 * Dataset record id: teacher::codenet_ded8aa96474b9243_simple_seed::grounded_direct_v1
 * sample_id: codenet_ded8aa96474b9243_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_fp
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
void select_rows(int R, int C, const float arr[R][C], const float arr2[R][C], const int choose_arr[R], float tempA[R][C]) {
    for (int i = 0; i < R; i++) {
        if (choose_arr[i]) {
            for (int j = 0; j < C; j++) {
                tempA[i][j] = arr[i][j];
            }
        } else {
            for (int j = 0; j < C; j++) {
                tempA[i][j] = arr2[i][j];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void select_rows(int R, int C, const float arr[R][C], const float arr2[R][C], const int choose_arr[R], float tempA[R][C])
{
    for (int i = 0; i < R; i++) {
        const float *src = choose_arr[i] ? &arr[i][0] : &arr2[i][0];
        float *dst = &tempA[i][0];

        int j = 0;
        while (j < C) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(C - j));
            vfloat32m4_t v = __riscv_vle32_v_f32m4(src + j, vl);
            __riscv_vse32_v_f32m4(dst + j, v, vl);
            j += (int)vl;
        }
    }
}

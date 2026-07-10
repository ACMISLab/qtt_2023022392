/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6328
 * Dataset record id: teacher::codenet_40e78f7652e19f5c_simple_seed::skeleton_first_v1
 * sample_id: codenet_40e78f7652e19f5c_simple_seed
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
int sum_column_majority(int R, int C, const int a[R][C]) {
    int res = 0;
    for (int j = 0; j < C; ++j) {
        int upNum = 0;
        for (int i = 0; i < R; ++i) {
            if (a[i][j]) {
                ++upNum;
            }
        }
        res += (upNum > (R - upNum)) ? upNum : (R - upNum);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_column_majority(int R, int C, const int a[R][C])
{
    if (R <= 0 || C <= 0) {
        return 0;
    }

    int counts[C];
    for (int j = 0; j < C;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));

        vint32m1_t vc = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < R; ++i) {
            const int *row = &a[i][0];
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(const void *)(row + j), vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

            vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, nz, vl);
            vc = __riscv_vadd_vv_i32m1(vc, vinc, vl);
        }

        __riscv_vse32_v_i32m1((int32_t *)(void *)(counts + j), vc, vl);
        j += (int)vl;
    }

    int res = 0;
    for (int j = 0; j < C; ++j) {
        int upNum = counts[j];
        int downNum = R - upNum;
        res += (upNum > downNum) ? upNum : downNum;
    }

    return res;
}

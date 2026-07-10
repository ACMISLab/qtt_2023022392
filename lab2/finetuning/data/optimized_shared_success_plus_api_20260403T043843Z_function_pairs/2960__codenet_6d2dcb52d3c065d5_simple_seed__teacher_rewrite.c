/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2960
 * Dataset record id: teacher::codenet_6d2dcb52d3c065d5_simple_seed::grounded_direct_v1
 * sample_id: codenet_6d2dcb52d3c065d5_simple_seed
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
void flip_majority_columns(int R, int C, int m[R][C]) {
    for (int j = 0; j < C; ++j) {
        int cnt = 0;
        for (int i = 0; i < R; ++i) {
            cnt += m[i][j];
        }
        if (cnt > R / 2) {
            for (int i = 0; i < R; ++i) {
                m[i][j] = 1 ^ m[i][j];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void flip_majority_columns(int R, int C, int m[R][C])
{
    for (int j = 0; j < C; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));

        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
        for (int i = 0; i < R; ++i) {
            const int32_t *rowp = (const int32_t *)&m[i][j];
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        const int half = R / 2;
        const vbool32_t mflip = __riscv_vmsgt_vx_i32m1_b32(vsum, half, vl);

        if (__riscv_vcpop_m_b32(mflip, vl) != 0) {
            for (int i = 0; i < R; ++i) {
                int32_t *rowp = (int32_t *)&m[i][j];
                const vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
                const vint32m1_t vflip = __riscv_vxor_vx_i32m1(v, 1, vl);
                const vint32m1_t vout = __riscv_vmerge_vvm_i32m1(v, vflip, mflip, vl);
                __riscv_vse32_v_i32m1(rowp, vout, vl);
            }
        }

        j += (int)vl;
    }
}

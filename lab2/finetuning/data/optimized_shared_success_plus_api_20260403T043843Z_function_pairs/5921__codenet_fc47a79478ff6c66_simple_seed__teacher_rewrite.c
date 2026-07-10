/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5921
 * Dataset record id: teacher::codenet_fc47a79478ff6c66_simple_seed::grounded_direct_v1
 * sample_id: codenet_fc47a79478ff6c66_simple_seed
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
void build_senc(int R, int C, const int sen[R + 1][C + 1], const int flg[R + 1], int senc[R + 1][C + 1]) {
    for (int i = 1; i <= R; i++) {
        for (int j = 1; j <= C; j++) {
            senc[i][j] = sen[i][j];
            if (flg[i] == 1) {
                if (senc[i][j] == 1) {
                    senc[i][j] = 0;
                } else if (senc[i][j] == 0) {
                    senc[i][j] = 1;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_senc(int R, int C, const int sen[R + 1][C + 1], const int flg[R + 1], int senc[R + 1][C + 1])
{
    for (int i = 1; i <= R; i++) {
        int j = 1;
        if (flg[i] != 1) {
            while (j <= C) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j + 1));
                const int32_t *src = (const int32_t *)&sen[i][j];
                int32_t *dst = (int32_t *)&senc[i][j];
                vint32m1_t v = __riscv_vle32_v_i32m1(src, vl);
                __riscv_vse32_v_i32m1(dst, v, vl);
                j += (int)vl;
            }
        } else {
            while (j <= C) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j + 1));
                const int32_t *src = (const int32_t *)&sen[i][j];
                int32_t *dst = (int32_t *)&senc[i][j];

                vint32m1_t v = __riscv_vle32_v_i32m1(src, vl);
                __riscv_vse32_v_i32m1(dst, v, vl);

                vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
                vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
                vbool32_t m01 = __riscv_vmor_mm_b32(m0, m1, vl);

                vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t toggled = __riscv_vsub_vv_i32m1(ones, v, vl);
                __riscv_vse32_v_i32m1_m(m01, dst, toggled, vl);

                j += (int)vl;
            }
        }
    }
}

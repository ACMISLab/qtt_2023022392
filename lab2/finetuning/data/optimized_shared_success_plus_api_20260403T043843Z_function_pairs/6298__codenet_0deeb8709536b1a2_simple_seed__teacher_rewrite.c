/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6298
 * Dataset record id: teacher::codenet_0deeb8709536b1a2_simple_seed::skeleton_first_v1
 * sample_id: codenet_0deeb8709536b1a2_simple_seed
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
int calc(int bit, int r, int c, int field[r][c]) {
    int ret = 0;
    for (int i = 0; i < r; i++) {
        int flip = (bit >> i) & 1;
        for (int j = 0; j < c; j++) {
            if (flip) {
                field[i][j] = !field[i][j];
            }
            ret += (field[i][j] != 0);
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(int bit, int r, int c, int field[r][c])
{
    int ret = 0;
    if (r <= 0 || c <= 0) return 0;

    for (int i = 0; i < r; i++) {
        int flip = (bit >> i) & 1;
        int32_t *row = (int32_t *)&field[i][0];

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int j = 0;
        while (j < c) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);

            const vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);

            if (flip) {
                vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vx, 0, vl);
                vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vzeros, vones, m_zero, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row + j), vnew, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vnew, vl);
            } else {
                vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vx, 0, vl);
                vint32m1_t v01 = __riscv_vmerge_vvm_i32m1(vzeros, vones, m_nz, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v01, vl);
            }

            j += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        ret += (int)__riscv_vmv_x_s_i32m1_i32(vred);
    }

    return ret;
}

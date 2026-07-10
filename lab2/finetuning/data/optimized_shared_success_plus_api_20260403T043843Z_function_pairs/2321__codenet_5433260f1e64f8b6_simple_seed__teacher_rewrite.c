/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2321
 * Dataset record id: teacher::codenet_5433260f1e64f8b6_simple_seed::grounded_direct_v1
 * sample_id: codenet_5433260f1e64f8b6_simple_seed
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
int simple_seed_toggle(int now, int R, int C, const int hako[], int osen[R][C]) {
    int val = 0;
    int i, j;

    if (now == R) {
        for (i = 0; i < R; i++) {
            if (hako[i] == 1) {
                for (j = 0; j < C; j++) {
                    osen[i][j] = (osen[i][j] == 1) ? 0 : 1;
                }
            }
        }
        for (i = 0; i < C; i++) {
            val += osen[0][i];
        }
    }

    return val;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_toggle(int now, int R, int C, const int hako[], int osen[R][C])
{
    int val = 0;

    if (now == R) {
        for (int i = 0; i < R; i++) {
            if (hako[i] == 1) {
                if (C > 0) {
                    size_t j = 0;
                    int32_t *row = (int32_t *)&osen[i][0];
                    while (j < (size_t)C) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)C - j);
                        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
                        vbool32_t meq1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);

                        vint32m1_t vout = __riscv_vmv_v_x_i32m1(1, vl);
                        vout = __riscv_vadd_vx_i32m1_m(meq1, vout, -1, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(row + j), vout, vl);
                        j += vl;
                    }
                }
            }
        }

        if (C > 0) {
            const size_t n = (size_t)C;
            const size_t vlmax = __riscv_vsetvl_e32m1(n);
            const int32_t *row0 = (const int32_t *)&osen[0][0];

            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
            size_t j = 0;
            while (j < n) {
                size_t vl = __riscv_vsetvl_e32m1(n - j);
                vint32m1_t v = __riscv_vle32_v_i32m1(row0 + j, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                j += vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
            int32_t tmp;
            __riscv_vse32_v_i32m1(&tmp, red, 1);
            val = (int)tmp;
        }
    }

    return val;
}

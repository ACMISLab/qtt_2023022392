/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1875
 * Dataset record id: teacher::codenet_43200abea8993f97_simple_seed::grounded_direct_v1
 * sample_id: codenet_43200abea8993f97_simple_seed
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
int count(const int *a, const int *flg, int R, int C) {
    int c = 0;
    for (int i = 0; i < C; i++) {
        int v = 0;
        for (int j = 0; j < R; j++) {
            if ((!flg[j] && a[j * C + i]) || (flg[j] && !a[j * C + i])) {
                v++;
            }
        }
        c += (v > (R - v)) ? v : (R - v);
    }
    return c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count(const int *a, const int *flg, int R, int C)
{
    if (R <= 0 || C <= 0) {
        return 0;
    }

    int c = 0;

    for (int col = 0; col < C;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - col));
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < R; ++j) {
            const int32_t *rowp = (const int32_t *)(a + (size_t)j * (size_t)C + (size_t)col);
            vint32m1_t avec = __riscv_vle32_v_i32m1(rowp, vl);

            if (flg[j] != 0) {
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(avec, 0, vl);
                vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);
            } else {
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(avec, 0, vl);
                vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);
            }
        }

        vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vl);
        vint32m1_t vRv = __riscv_vsub_vv_i32m1(vR, vcnt, vl);
        vint32m1_t vmaxv = __riscv_vmax_vv_i32m1(vcnt, vRv, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vmaxv, vzero, vl);

        int32_t lane0 = 0;
        size_t vl1 = __riscv_vsetvl_e32m1(1);
        __riscv_vse32_v_i32m1(&lane0, red, vl1);
        c += (int)lane0;

        col += (int)vl;
    }

    return c;
}

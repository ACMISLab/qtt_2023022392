/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4288
 * Dataset record id: teacher::codenet_a49cba808ada4eaa_simple_seed::grounded_direct_v1
 * sample_id: codenet_a49cba808ada4eaa_simple_seed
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
int finalize_column_majority_score(const unsigned char *a, int R, int C, int idx) {
    if (idx < C) {
        return 0;
    }
    int ret = 0;
    for (int i = 0; i < R; ++i) {
        int cnt = 0;
        for (int j = 0; j < C; ++j) {
            if (*(a + j * R + i)) {
                ++cnt;
            }
        }
        ret += (cnt > C - cnt) ? cnt : (C - cnt);
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int finalize_column_majority_score(const unsigned char *a, int R, int C, int idx)
{
    if (idx < C) {
        return 0;
    }
    if (R <= 0 || C <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m4();
    vint32m4_t vret = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int i0 = 0; i0 < R;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(R - i0));
        vint32m4_t cntv = __riscv_vmv_v_x_i32m4(0, vl);

        const unsigned char *base = a + i0;
        for (int j = 0; j < C; ++j) {
            const uint8_t *p = (const uint8_t *)(base + (ptrdiff_t)j * (ptrdiff_t)R);
            vuint8m1_t v = __riscv_vle8_v_u8m1(p, vl);
            vbool8_t m = __riscv_vmsne_vx_u8m1_b8(v, (uint8_t)0, vl);
            cntv = __riscv_vadd_vx_i32m4_m(m, cntv, 1, vl);
        }

        vint32m4_t other = __riscv_vrsub_vx_i32m4(cntv, C, vl);
        vint32m4_t maj = __riscv_vmax_vv_i32m4(cntv, other, vl);
        vret = __riscv_vadd_vv_i32m4(vret, maj, vl);

        i0 += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vret, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

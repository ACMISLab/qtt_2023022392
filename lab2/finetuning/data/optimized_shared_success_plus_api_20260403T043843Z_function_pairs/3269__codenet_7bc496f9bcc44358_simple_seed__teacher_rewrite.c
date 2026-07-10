/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3269
 * Dataset record id: teacher::codenet_7bc496f9bcc44358_simple_seed::grounded_direct_v1
 * sample_id: codenet_7bc496f9bcc44358_simple_seed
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
int simple_seed(int R, int C, const int sen[C][R], const int tmp[C][R]) {
    int res = 0;
    for (int j = 0; j < R; j++) {
        int a = 0;
        for (int k = 0; k < C; k++) {
            a += (sen[k][j] + tmp[k][j]) % 2;
        }
        res += (a < (C - a)) ? a : (C - a);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int R, int C, const int sen[C][R], const int tmp[C][R])
{
    int res = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)R);
    if (vlmax == 0) {
        return 0;
    }

    int vlmax_i = (int)vlmax;
    int j = 0;

    vint32m1_t vres = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vC = __riscv_vmv_v_x_i32m1(C, vlmax);

    for (; j + vlmax_i <= R; j += vlmax_i) {
        vint32m1_t va = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int k = 0; k < C; k++) {
            const int32_t *sp = (const int32_t *)(const void *)&sen[k][j];
            const int32_t *tp = (const int32_t *)(const void *)&tmp[k][j];

            vint32m1_t vs = __riscv_vle32_v_i32m1(sp, vlmax);
            vint32m1_t vt = __riscv_vle32_v_i32m1(tp, vlmax);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vs, vt, vlmax);
            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vsum, 2, vlmax);
            va = __riscv_vadd_vv_i32m1(va, vrem, vlmax);
        }

        vint32m1_t vca = __riscv_vsub_vv_i32m1(vC, va, vlmax);
        vint32m1_t vmin = __riscv_vmin_vv_i32m1(va, vca, vlmax);
        vres = __riscv_vadd_vv_i32m1(vres, vmin, vlmax);
    }

    {
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vres, vzero, vlmax);
        int32_t sum = 0;
        __riscv_vse32_v_i32m1(&sum, vred, 1);
        res = (int)sum;
    }

    for (; j < R; j++) {
        int a = 0;
        for (int k = 0; k < C; k++) {
            a += (sen[k][j] + tmp[k][j]) % 2;
        }
        int ca = C - a;
        res += (a < ca) ? a : ca;
    }

    return res;
}

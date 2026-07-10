/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6070
 * Dataset record id: teacher::codenet_552d919e2d43cc19_simple_seed::whitelist_strict_v1
 * sample_id: codenet_552d919e2d43cc19_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void simple_seed_min_extract(int *restrict y, int *restrict MIN, int l) {
    for (int j = 0; j < l; ++j) {
        int i = y[0];
        int tmp = 0;
        for (int t = 0; t < l; ++t) {
            int yt = y[t];
            int take = (i >= yt);
            i = take ? yt : i;
            tmp = take ? t : tmp;
        }
        y[tmp] = 9;
        MIN[j] = i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_min_extract(int *restrict y, int *restrict MIN, int l)
{
    if (l <= 0) {
        return;
    }

    int32_t *yp = (int32_t *)y;
    size_t n = (size_t)l;
    size_t vlmax = __riscv_vsetvl_e32m4(n);

    for (int j = 0; j < l; ++j) {
        size_t remaining = n;
        size_t offset = 0;

        vint32m4_t vmin = __riscv_vmv_v_x_i32m4(INT32_MAX, vlmax);
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m4(remaining);
            vint32m4_t v = __riscv_vle32_v_i32m4(yp + offset, vl);
            vmin = __riscv_vmin_vv_i32m4(vmin, v, vl);
            offset += vl;
            remaining -= vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(INT32_MAX, 1);
        vint32m1_t vres = __riscv_vredmin_vs_i32m4_i32m1(vmin, vinit, vlmax);
        int minval = (int)__riscv_vmv_x_s_i32m1_i32(vres);

        int tmp = 0;
        for (int t = l - 1; t >= 0; --t) {
            if (y[t] == minval) {
                tmp = t;
                break;
            }
        }
        y[tmp] = 9;
        MIN[j] = minval;
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5155
 * Dataset record id: teacher::codenet_cbe47951e275bb55_simple_seed::grounded_direct_v1
 * sample_id: codenet_cbe47951e275bb55_simple_seed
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
int update_maxn_if_step_eq_r(int step, int r, int c, const int g[r][c], int maxn)
{
    if (step == r)
    {
        int num = 0;
        for (int i = 0; i < c; ++i)
        {
            int res = 0;
            for (int j = 0; j < r; ++j)
            {
                res += g[j][i];
            }
            num += (res > (r - res)) ? res : (r - res);
        }
        maxn = (num > maxn) ? num : maxn;
    }
    return maxn;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_maxn_if_step_eq_r(int step, int r, int c, const int g[r][c], int maxn)
{
    if (step != r) {
        return maxn;
    }

    if (c <= 0) {
        return (0 > maxn) ? 0 : maxn;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vnum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < c;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < r; ++j) {
            vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&g[j][i], vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        vint32m1_t valt = __riscv_vsub_vv_i32m1(vr, vacc, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vacc, valt, vl);

        vnum = __riscv_vadd_vv_i32m1(vnum, vmax, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vnum, vzero, vlmax);
    int32_t red_buf[1];
    __riscv_vse32_v_i32m1(red_buf, vsum, 1);

    int num = (int)red_buf[0];
    return (num > maxn) ? num : maxn;
}

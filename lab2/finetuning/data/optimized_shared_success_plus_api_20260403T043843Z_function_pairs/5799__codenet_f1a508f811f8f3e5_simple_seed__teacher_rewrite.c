/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5799
 * Dataset record id: teacher::codenet_f1a508f811f8f3e5_simple_seed::grounded_direct_v1
 * sample_id: codenet_f1a508f811f8f3e5_simple_seed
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
int dfs(int d, int r, int c, const int *senbei) {
    if (d != r) {
        return 0;
    }
    int ret = 0;
    for (int i = 0; i < c; ++i) {
        int t = 0;
        for (int j = 0; j < r; ++j) {
            t += senbei[j * c + i];
        }
        ret += (t > (r - t)) ? t : (r - t);
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dfs(int d, int r, int c, const int *senbei)
{
    if (d != r || c <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < c) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < r; ++j) {
            const int32_t *base = (const int32_t *)senbei + (size_t)j * (size_t)c + (size_t)i;
            vint32m1_t vrow = __riscv_vle32_v_i32m1(base, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vr, vsum, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vsum, vother, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vmax, vl);

        i += (int)vl;
    }

    int32_t ret;
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    __riscv_vse32_v_i32m1(&ret, vred, 1);
    return (int)ret;
}

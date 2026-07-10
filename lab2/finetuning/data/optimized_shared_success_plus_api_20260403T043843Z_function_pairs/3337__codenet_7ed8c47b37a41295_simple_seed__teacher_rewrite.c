/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3337
 * Dataset record id: teacher::codenet_7ed8c47b37a41295_simple_seed::grounded_direct_v1
 * sample_id: codenet_7ed8c47b37a41295_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int dfs(int *tab, int n){
    int count = 0;
    for (int i = 0; i < n; ++i) {
        int v = tab[i];
        int active = v != 0;
        tab[i] = 0;
        count += active;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dfs(int *tab, int n)
{
    if (n <= 0) {
        return 0;
    }

    int i = 0;
    int32_t *base = (int32_t *)tab;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(base + i, vl);

        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, nz, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, inc, vl);

        __riscv_vse32_v_i32m1(base + i, vzero, vl);

        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

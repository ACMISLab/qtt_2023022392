/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1777
 * Dataset record id: teacher::codenet_3f97ba39952a72ce_simple_seed::grounded_direct_v1
 * sample_id: codenet_3f97ba39952a72ce_simple_seed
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
void eratosthenes(int *isprime, int lim){
    for (int i = 0; i < lim; ++i){
        int v = isprime[i];
        isprime[i] = (i >= 2) && (v != 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratosthenes(int *isprime, int lim)
{
    if (lim <= 0) {
        return;
    }

    int32_t *p = (int32_t *)isprime;

    p[0] = 0;
    if (lim <= 1) {
        return;
    }
    p[1] = 0;
    if (lim <= 2) {
        return;
    }

    for (int i = 2; i < lim;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lim - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(p + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t r = __riscv_vmerge_vxm_i32m1(z, 1, m, vl);
        __riscv_vse32_v_i32m1(p + i, r, vl);
        i += (int)vl;
    }
}

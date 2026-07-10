/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1710
 * Dataset record id: teacher::codenet_3cf708639d340691_simple_seed::grounded_direct_v1
 * sample_id: codenet_3cf708639d340691_simple_seed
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
int simple_seed(const int *table, int n, int *memo2) {
    int m = n + 1;
    for (int i = n; i >= 1; --i) {
        int v = table[i];
        int x = 1 + (n - v);
        m = (((v & 1) != 0) && (x < m)) ? x : m;
    }
    memo2[n] = m;
    return m;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *table, int n, int *memo2)
{
    int base = n + 1;
    int m = base;

    if (n >= 1) {
        const int32_t *t = (const int32_t *)table;
        size_t n_elems = (size_t)n;
        size_t vlmax = __riscv_vsetvl_e32m1(n_elems);
        size_t vec_elems = (n_elems / vlmax) * vlmax;

        vint32m1_t vbest = __riscv_vmv_v_x_i32m1((int32_t)base, vlmax);

        size_t idx = 1;
        for (size_t processed = 0; processed < vec_elems; processed += vlmax) {
            vint32m1_t vv = __riscv_vle32_v_i32m1(t + idx, vlmax);
            vint32m1_t vneg = __riscv_vmul_vx_i32m1(vv, (int32_t)-1, vlmax);
            vint32m1_t vx = __riscv_vadd_vx_i32m1(vneg, (int32_t)base, vlmax);

            vint32m1_t vodd = __riscv_vand_vx_i32m1(vv, 1, vlmax);
            vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vlmax);

            vbool32_t meven = __riscv_vmnot_m_b32(modd, vlmax);
            vint32m1_t vfiltered = __riscv_vmerge_vxm_i32m1(vx, (int32_t)base, meven, vlmax);
            vbest = __riscv_vmin_vv_i32m1(vbest, vfiltered, vlmax);

            idx += vlmax;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)base, vlmax);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlmax);
        m = (int)__riscv_vmv_x_s_i32m1_i32(vred);

        for (size_t k = idx; k <= (size_t)n; ++k) {
            int v = table[k];
            if ((v & 1) != 0) {
                int x = base - v;
                if (x < m) {
                    m = x;
                }
            }
        }
    }

    memo2[n] = m;
    return m;
}

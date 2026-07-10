/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1571
 * Dataset record id: teacher::codenet_381a906afa70a4c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_381a906afa70a4c0_simple_seed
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
int getCost(int s, const int *d, int V) {
    int res = 0;
    for (int i = 0; i < V; ++i) {
        res += *(d + i);
    }
    if (s >= 0 && s < V) {
        res -= d[s];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int getCost(int s, const int *d, int V)
{
    int res = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < V) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(V - i));
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vd, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    res = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    if (s >= 0 && s < V) {
        res -= d[s];
    }
    return res;
}

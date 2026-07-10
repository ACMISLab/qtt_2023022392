/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5979
 * Dataset record id: teacher::codenet_0e25cee19aebd56c_simple_seed::whitelist_strict_v1
 * sample_id: codenet_0e25cee19aebd56c_simple_seed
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
int all_hit(int n, const int *restrict hit) {
    int ok = 1;
    for (int i = 0; i < n; ++i) {
        ok &= (hit[i] != 0);
    }
    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int all_hit(int n, const int *restrict hit)
{
    if (n <= 0) {
        return 1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t acc = __riscv_vmv_v_x_u32m1(0u, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v = __riscv_vle32_v_i32m1(hit + i, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

        vuint32m1_t zeros = __riscv_vmv_v_x_u32m1(0u, vl);
        vuint32m1_t hits = __riscv_vmerge_vxm_u32m1(zeros, 1u, m, vl);
        acc = __riscv_vadd_vv_u32m1(acc, hits, vl);

        i += (int)vl;
    }

    vuint32m1_t zero = __riscv_vmv_v_x_u32m1(0u, 1);
    vuint32m1_t sum = __riscv_vredsum_vs_u32m1_u32m1(acc, zero, vlmax);
    return (__riscv_vmv_x_s_u32m1_u32(sum) == (uint32_t)n) ? 1 : 0;
}

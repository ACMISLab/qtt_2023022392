/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3971
 * Dataset record id: teacher::codenet_98484a5e88fe8135_simple_seed::grounded_direct_v1
 * sample_id: codenet_98484a5e88fe8135_simple_seed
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
int clear_multiples(int *is_prime, int i, int limit) {
    int changed = 0;
    for (int j = i * i; j < limit; j += i) {
        changed += (is_prime[j] != 0);
        is_prime[j] = 0;
    }
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_multiples(int *is_prime, int i, int limit)
{
    int j = i * i;
    if (j >= limit) {
        return 0;
    }

    int32_t *base = (int32_t *)is_prime + j;
    ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
    size_t remaining = (size_t)((limit - j + i - 1) / i);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vchanged = __riscv_vmv_v_x_u32m1(0, vlmax);

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, stride_bytes, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vchanged = __riscv_vadd_vx_u32m1_m(m, vchanged, 1u, vl);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(base, stride_bytes, vz, vl);
        base += (ptrdiff_t)vl * (ptrdiff_t)i;
        remaining -= vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vchanged, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}

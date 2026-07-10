/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5839
 * Dataset record id: teacher::codenet_f4f20adeeacb6ea5_simple_seed::grounded_direct_v1
 * sample_id: codenet_f4f20adeeacb6ea5_simple_seed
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
int count_primes_from_flags(const unsigned char *found, int m) {
    int prime_count = 0;
    for (int i = 2; i < m; ++i) {
        prime_count += (found[i] == 0);
    }
    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_primes_from_flags(const unsigned char *found, int m)
{
    if (m <= 2) return 0;

    const uint8_t *base = (const uint8_t *)found;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(m - 2));
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vacc = vzero;

    for (int i = 2; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));

        vuint8mf4_t v = __riscv_vle8_v_u8mf4(base + (size_t)i, vl);
        vbool32_t is_zero = __riscv_vmseq_vx_u8mf4_b32(v, (uint8_t)0, vl);

        vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1u, vl);
        vuint32m1_t vstep = __riscv_vmerge_vvm_u32m1(vzero, vone, is_zero, vl);
        vacc = __riscv_vadd_vv_u32m1(vacc, vstep, vl);

        i += (int)vl;
    }

    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}

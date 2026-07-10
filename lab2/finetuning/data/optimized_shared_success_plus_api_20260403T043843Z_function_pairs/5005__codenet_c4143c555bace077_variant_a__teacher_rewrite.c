/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5005
 * Dataset record id: teacher::codenet_c4143c555bace077_variant_a::grounded_direct_v1
 * sample_id: codenet_c4143c555bace077_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int SetFalseToMultiples(int *isPrime, int max_number, int prime) {
    int updated = 0;
    if (isPrime == 0 || max_number <= 0 || prime <= 1) {
        return 0;
    }
    for (int i = prime * 2; i < max_number; i += prime) {
        if (isPrime[i] != 0) {
            isPrime[i] = 0;
            updated++;
        }
    }
    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int SetFalseToMultiples(int *isPrime, int max_number, int prime)
{
    if (isPrime == 0 || max_number <= 0 || prime <= 1) {
        return 0;
    }

    int limit = (max_number - 1) / prime;
    if (limit < 2) {
        return 0;
    }

    const long stride_bytes = (long)prime * (long)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);

    int remaining = limit - 1;
    int j_base = 2;

    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        int32_t *p = (int32_t *)(isPrime + j_base * prime);

        vint32m1_t v = __riscv_vlse32_v_i32m1(p, stride_bytes, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1_m(m, p, stride_bytes, vz, vl);

        vcount = __riscv_vadd_vx_i32m1_m(m, vcount, 1, vl);

        j_base += (int)vl;
        remaining -= (int)vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero_max, vlmax);
    int32_t lane0[1];
    __riscv_vse32_v_i32m1(lane0, red, 1);
    return (int)lane0[0];
}

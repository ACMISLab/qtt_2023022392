/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0621
 * Dataset record id: teacher::codenet_015d8b02f1ee0880_simple_seed::grounded_direct_v1
 * sample_id: codenet_015d8b02f1ee0880_simple_seed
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
void init_prime_flags(int *prime, int Pr) {
    for (int i = 0; i <= Pr; ++i) {
        prime[i] = (i >= 2) ? 1 : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_prime_flags(int *prime, int Pr)
{
    if (Pr < 0) {
        return;
    }

    prime[0] = 0;
    if (Pr < 1) {
        return;
    }
    prime[1] = 0;
    if (Pr < 2) {
        return;
    }

    int32_t *p = (int32_t *)(prime + 2);
    size_t remaining = (size_t)(Pr - 1);
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        vint32m8_t vone = __riscv_vmv_v_x_i32m8(1, vl);
        __riscv_vse32_v_i32m8(p, vone, vl);
        p += vl;
        remaining -= vl;
    }
}

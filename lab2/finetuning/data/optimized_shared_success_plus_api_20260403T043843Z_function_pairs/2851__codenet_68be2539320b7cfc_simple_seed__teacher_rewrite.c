/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2851
 * Dataset record id: teacher::codenet_68be2539320b7cfc_simple_seed::grounded_direct_v1
 * sample_id: codenet_68be2539320b7cfc_simple_seed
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
void Eratosthenes(int max_p, unsigned char *prime){
    for(int i = 0; i <= max_p; ++i){
        prime[i] = (unsigned char)(i >= 2);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Eratosthenes(int max_p, unsigned char *prime)
{
    if (max_p < 0) return;

    prime[0] = (unsigned char)0;
    if (max_p >= 1) prime[1] = (unsigned char)0;
    if (max_p < 2) return;

    unsigned char *p = prime + 2;
    size_t n = (size_t)(max_p - 1);
    while (n) {
        size_t vl = __riscv_vsetvl_e8m8(n);
        vuint8m8_t ones = __riscv_vmv_v_x_u8m8(1, vl);
        __riscv_vse8_v_u8m8(p, ones, vl);
        p += vl;
        n -= vl;
    }
}

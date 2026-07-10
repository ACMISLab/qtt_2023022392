/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1138
 * Dataset record id: teacher::codenet_2876820ffb2a49e5_simple_seed::grounded_direct_v1
 * sample_id: codenet_2876820ffb2a49e5_simple_seed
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
void sieve_step(unsigned char *is_prime, int max_n, int i){
    for(int j = i + i; j < max_n; j += i){
        is_prime[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_step(unsigned char *is_prime, int max_n, int i)
{
    const long stride = (long)i;
    int j = i + i;
    for (; j < max_n; ) {
        int remaining = max_n - j;
        int avl = (remaining + i - 1) / i;
        size_t vl = __riscv_vsetvl_e8m1((size_t)avl);

        vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
        __riscv_vsse8_v_u8m1((uint8_t *)(is_prime + j), stride, vz, vl);

        j += (int)vl * i;
    }
}

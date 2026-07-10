/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5947
 * Dataset record id: teacher::codenet_fec5d425e727f17f_simple_seed::grounded_direct_v1
 * sample_id: codenet_fec5d425e727f17f_simple_seed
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
void seed_prime_flags(_Bool *prime, int n){
    for(int i = 0; i <= n; ++i){
        prime[i] = (i == 2) || ((i > 2) && ((i & 1) != 0));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_prime_flags(_Bool *prime, int n)
{
    if (n < 0) return;

    prime[0] = (_Bool)0;
    if (n == 0) return;
    prime[1] = (_Bool)0;
    if (n == 1) return;
    prime[2] = (_Bool)1;
    if (n == 2) return;
    prime[3] = (_Bool)1;
    if (n == 3) return;

    int i = 4;
    while (i <= n && (((uintptr_t)(const void *)(prime + i)) & (uintptr_t)3) != 0) {
        prime[i] = (_Bool)(i & 1);
        ++i;
    }
    if (i > n) return;

    int remaining = n - i + 1;
    int word_count = remaining >> 2;
    if (word_count > 0) {
        uint32_t word = (i & 1) ? 0x00010001u : 0x01000100u;
        int32_t *p32 = (int32_t *)(void *)(prime + i);

        const size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vw = __riscv_vmv_v_x_i32m1((int32_t)word, vlmax);

        int w = 0;
        while (w < word_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(word_count - w));
            __riscv_vse32_v_i32m1(p32 + w, vw, vl);
            w += (int)vl;
        }
        i += (word_count << 2);
    }

    for (; i <= n; ++i) {
        prime[i] = (_Bool)(i & 1);
    }
}

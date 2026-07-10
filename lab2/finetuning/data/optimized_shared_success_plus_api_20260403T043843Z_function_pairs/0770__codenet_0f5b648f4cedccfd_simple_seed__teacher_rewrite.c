/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0770
 * Dataset record id: teacher::codenet_0f5b648f4cedccfd_simple_seed::grounded_direct_v1
 * sample_id: codenet_0f5b648f4cedccfd_simple_seed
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
void makeprime(int ccc, unsigned char *prime){
    for (int iii = 0; iii <= ccc; ++iii){
        prime[iii] = (unsigned char)(iii > 1);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void makeprime(int ccc, unsigned char *prime)
{
    if (ccc < 0) return;

    size_t n = (size_t)ccc + 1u;
    if (n >= 1u) prime[0] = 0;
    if (n >= 2u) prime[1] = 0;
    if (n <= 2u) return;

    unsigned char *p = prime + 2;
    size_t remaining = n - 2u;

    while (remaining) {
        size_t vl = __riscv_vsetvl_e8m1(remaining);
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((unsigned char)1, vl);
        __riscv_vse8_v_u8m1(p, vone, vl);
        p += vl;
        remaining -= vl;
    }
}

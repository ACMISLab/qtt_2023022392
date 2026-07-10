/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3635
 * Dataset record id: teacher::codenet_8b7e1979088c6bcd_simple_seed::grounded_direct_v1
 * sample_id: codenet_8b7e1979088c6bcd_simple_seed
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
void Sieve(unsigned char *primes, int n) {
    for (int i = 0; i < n; ++i) {
        unsigned char v = primes[i];
        primes[i] = (unsigned char)((i > 1) && (v != 0));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Sieve(unsigned char *primes, int n)
{
    if (n <= 0) return;
    primes[0] = (unsigned char)0;
    if (n <= 1) return;
    primes[1] = (unsigned char)0;

    for (int i = 2; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(primes + i), vl);
        vbool8_t nz = __riscv_vmsne_vx_u8m1_b8(v, (uint8_t)0, vl);
        vuint8m1_t z = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
        vuint8m1_t out = __riscv_vmerge_vxm_u8m1(z, (uint8_t)1, nz, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(primes + i), out, vl);
        i += (int)vl;
    }
}

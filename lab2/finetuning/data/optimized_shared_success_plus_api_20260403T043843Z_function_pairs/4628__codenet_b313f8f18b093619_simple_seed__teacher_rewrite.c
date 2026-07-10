/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4628
 * Dataset record id: teacher::codenet_b313f8f18b093619_simple_seed::grounded_direct_v1
 * sample_id: codenet_b313f8f18b093619_simple_seed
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
void makeSieve(unsigned char *sieve, int mx) {
    int i, j;
    for (i = 0; i < mx; ++i) {
        sieve[i] = 0;
    }
    if (mx > 0) sieve[0] = 1;
    if (mx > 1) sieve[1] = 1;

    for (i = 2; i * i < mx; ++i) {
        if (!sieve[i]) {
            for (j = i * i; j < mx; j += i) {
                sieve[j] = 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void makeSieve(unsigned char *sieve, int mx)
{
    int i, j;

    if (mx <= 0) return;

    for (i = 0; i < mx; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(mx - i));
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(sieve + i, vz, vl);
        i += (int)vl;
    }

    sieve[0] = 1;
    if (mx > 1) sieve[1] = 1;

    for (i = 2; i * i < mx; ++i) {
        if (!sieve[i]) {
            for (j = i * i; j < mx; j += i) {
                sieve[j] = 1;
            }
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6085
 * Dataset record id: teacher::codenet_5fa866e36b87ee38_simple_seed::whitelist_strict_v1
 * sample_id: codenet_5fa866e36b87ee38_simple_seed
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
void sieve_mark_basic(int MAX, unsigned char *restrict prime) {
    if (MAX >= 2) {
        prime[2] = 1;
    }

    int lim = 0;
    while ((lim + 1) <= MAX / (lim + 1)) {
        ++lim;
    }
    lim += 1;

    for (int i = 3; i <= lim && i <= MAX; ++i) {
        if (prime[i]) {
            int start = (i <= MAX / i) ? (i * i) : (MAX + 1);
            for (int j = start; j <= MAX; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_basic(int MAX, unsigned char *restrict prime)
{
    if (MAX >= 2) {
        prime[2] = 1;
    }

    int lim = 0;
    while ((lim + 1) <= MAX / (lim + 1)) {
        ++lim;
    }
    lim += 1;

    for (int i = 3; i <= lim && i <= MAX; ++i) {
        if (prime[i]) {
            int start = (i <= MAX / i) ? (i * i) : (MAX + 1);
            if (start > MAX) {
                continue;
            }

            int count = (MAX - start) / i + 1;
            unsigned char *p = prime + start;
            ptrdiff_t byte_stride = (ptrdiff_t)i;
            for (int k = 0; k < count; ) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(count - k));
                vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1(p, byte_stride, vz, vl);
                p += (ptrdiff_t)vl * byte_stride;
                k += (int)vl;
            }
        }
    }
}

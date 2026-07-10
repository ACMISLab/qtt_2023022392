/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5962
 * Dataset record id: teacher::codenet_ffb2b522b4203a66_simple_seed::grounded_direct_v1
 * sample_id: codenet_ffb2b522b4203a66_simple_seed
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
void mark_segment_prime_step(long long a, long long b, int i, unsigned char *restrict is_prime_small, unsigned char *restrict is_prime)
{
    if (is_prime_small[i]) {
        for (int j = 2 * i; (long long)j * j < b; j += i) {
            is_prime_small[j] = 0;
        }
        for (long long j = ((a + i - 1) / i) * (long long)i; j <= b; j += i) {
            is_prime[j - a] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_segment_prime_step(long long a, long long b, int i, unsigned char *restrict is_prime_small, unsigned char *restrict is_prime)
{
    if (!is_prime_small[i]) {
        return;
    }

    for (int j = i + i; (long long)j * (long long)j < b; j += i) {
        is_prime_small[j] = 0;
    }

    long long ii = (long long)i;
    long long start = ((a + ii - 1) / ii) * ii;
    if (start > b) {
        return;
    }

    unsigned char *p = is_prime + (start - a);
    ptrdiff_t stride = (ptrdiff_t)ii;
    long long count = (b - start) / ii + 1;

    long long t = 0;
    while (t < count) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(count - t));
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vsse8_v_u8m1(p, stride, vzero, vl);
        p += (long long)vl * ii;
        t += (long long)vl;
    }
}

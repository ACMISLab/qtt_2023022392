/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6143
 * Dataset record id: teacher::codenet_88bad13cb4700f89_simple_seed::whitelist_strict_v1
 * sample_id: codenet_88bad13cb4700f89_simple_seed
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
void mark_multiples(unsigned char *prime, int i, int max_n) {
    if (prime[i] != 0) {
        for (int j = 2; j * i <= max_n; ++j) {
            prime[i * j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_multiples(unsigned char *prime, int i, int max_n)
{
    if (prime[i] == 0) {
        return;
    }

    if (i == 0) {
        return;
    }

    int jmax = max_n / i;
    if (jmax < 2) {
        return;
    }

    unsigned char *p = prime + (ptrdiff_t)i * 2;
    ptrdiff_t stride = (ptrdiff_t)i;
    size_t count = (size_t)(jmax - 1);

    while (count) {
        size_t vl = __riscv_vsetvl_e8m1(count);
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vsse8_v_u8m1((uint8_t *)p, stride, vzero, vl);
        p += (ptrdiff_t)vl * stride;
        count -= vl;
    }
}

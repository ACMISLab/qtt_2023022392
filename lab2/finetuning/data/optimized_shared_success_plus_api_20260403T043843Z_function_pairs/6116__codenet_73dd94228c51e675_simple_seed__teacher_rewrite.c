/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6116
 * Dataset record id: teacher::codenet_73dd94228c51e675_simple_seed::whitelist_strict_v1
 * sample_id: codenet_73dd94228c51e675_simple_seed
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
void mkPrime(int n, _Bool *restrict p) {
    int i, j;
    if (n >= 0) p[0] = 0;
    if (n >= 1) p[1] = 0;
    for (i = 2; i <= n; ++i) p[i] = 1;
    for (i = 2; (long long)i * (long long)i <= n; ++i) {
        if (p[i]) {
            for (j = i * 2; j <= n; j += i) {
                p[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mkPrime(int n, _Bool *restrict p)
{
    if (n < 0) return;

    p[0] = 0;
    if (n >= 1) p[1] = 0;

    if (n >= 2) {
        unsigned char *pp = (unsigned char *)(p + 2);
        size_t remaining = (size_t)(n - 1);
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
            __riscv_vse8_v_u8m8(pp, vone, vl);
            pp += vl;
            remaining -= vl;
        }
    }

    for (int i = 2; (long long)i * (long long)i <= n; ++i) {
        if (p[i]) {
            int j = i * i;
            if (j > n) continue;
            size_t count = (size_t)((n - j) / i + 1);
            unsigned char *base = (unsigned char *)(p + j);
            ptrdiff_t stride = (ptrdiff_t)i;
            while (count) {
                size_t vl = __riscv_vsetvl_e8m8(count);
                vuint8m8_t vzero = __riscv_vmv_v_x_u8m8(0, vl);
                __riscv_vsse8_v_u8m8(base, stride, vzero, vl);
                base += (size_t)vl * (size_t)i;
                count -= vl;
            }
        }
    }
}

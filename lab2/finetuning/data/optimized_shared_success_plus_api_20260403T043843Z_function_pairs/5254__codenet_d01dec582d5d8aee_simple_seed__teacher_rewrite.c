/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5254
 * Dataset record id: teacher::codenet_d01dec582d5d8aee_simple_seed::grounded_direct_v1
 * sample_id: codenet_d01dec582d5d8aee_simple_seed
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
char *ltos(long long n, int L, char *restrict out) {
    for (int i = 0; i < L; ++i, n /= 10) {
        out[L - 1 - i] = (char)((n % 10) + '0');
    }
    out[L] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *ltos(long long n, int L, char *restrict out)
{
    if (L <= 0) {
        out[0] = '\0';
        return out;
    }

    int pos = L;
    while (pos > 0 && n != 0) {
        int digit = (int)(n % 10);
        out[--pos] = (char)(digit + '0');
        n /= 10;
    }

    if (pos > 0) {
        uint8_t *dst = (uint8_t *)out;
        size_t remaining = (size_t)pos;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)'0', vl);
            __riscv_vse8_v_u8m1(dst, vz, vl);
            dst += vl;
            remaining -= vl;
        }
    }

    out[L] = '\0';
    return out;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4505
 * Dataset record id: teacher::codenet_ae0b1fbd9ae064da_simple_seed::grounded_direct_v1
 * sample_id: codenet_ae0b1fbd9ae064da_simple_seed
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
int to_s(int n, int l, char *restrict s) {
    int len = 0;
    while (n) {
        s[len] = (char)((n % 10) + '0');
        ++len;
        n /= 10;
    }
    for (int i = len; i < l; ++i) {
        s[i] = '0';
    }
    return (l > len) ? l : len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int to_s(int n, int l, char *restrict s)
{
    int len = 0;
    while (n) {
        s[len] = (char)((n % 10) + '0');
        ++len;
        n /= 10;
    }

    if (l > len) {
        int i = len;
        size_t remaining = (size_t)(l - len);
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)'0', vl);
            __riscv_vse8_v_u8m1((uint8_t *)(s + i), vz, vl);
            i += (int)vl;
            remaining -= vl;
        }
    }

    return (l > len) ? l : len;
}

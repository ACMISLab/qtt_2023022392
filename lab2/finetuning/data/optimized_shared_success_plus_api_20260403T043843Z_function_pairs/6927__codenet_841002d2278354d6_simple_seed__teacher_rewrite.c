/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6927
 * Dataset record id: teacher::codenet_841002d2278354d6_simple_seed::grounded_direct_v1
 * sample_id: codenet_841002d2278354d6_simple_seed
 * split: val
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
void build_padded_copy(const char *src, int n, int L, char *s1, char *s2) {
    int i = 0;
    while (i < L) {
        char v = '0';
        if (i < n) v = src[i];
        s1[i] = v;
        s2[i] = v;
        i++;
    }
    s1[L] = '\0';
    s2[L] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_padded_copy(const char *src, int n, int L, char *s1, char *s2)
{
    if (L <= 0) {
        if (L == 0) {
            s1[0] = '\0';
            s2[0] = '\0';
        }
        return;
    }

    int limit_copy = n;
    if (limit_copy < 0) {
        limit_copy = 0;
    }
    if (limit_copy > L) {
        limit_copy = L;
    }

    int i = 0;
    while (i < limit_copy) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(limit_copy - i));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)src + i, vl);
        __riscv_vse8_v_u8m1((uint8_t *)s1 + i, v, vl);
        __riscv_vse8_v_u8m1((uint8_t *)s2 + i, v, vl);
        i += (int)vl;
    }

    while (i < L) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(L - i));
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)'0', vl);
        __riscv_vse8_v_u8m1((uint8_t *)s1 + i, vz, vl);
        __riscv_vse8_v_u8m1((uint8_t *)s2 + i, vz, vl);
        i += (int)vl;
    }

    s1[L] = '\0';
    s2[L] = '\0';
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4575
 * Dataset record id: teacher::codenet_b0b6bf8eca82c6b6_simple_seed::grounded_direct_v1
 * sample_id: codenet_b0b6bf8eca82c6b6_simple_seed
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
void simple_seed_fill(char *restrict a, int L, int m, int *restrict appeared, int *restrict appeared_count) {
    appeared[*appeared_count] = m;
    *appeared_count += 1;

    int len = 0;
    for (; len < L && a[len] != '\0'; ++len) {
    }
    for (int i = len; i < L; ++i) {
        a[i] = '0';
    }
    a[L] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_fill(char *restrict a, int L, int m, int *restrict appeared, int *restrict appeared_count) {
    appeared[*appeared_count] = m;
    *appeared_count += 1;

    int len = 0;
    for (; len < L && a[len] != '\0'; ++len) {
    }

    int i = len;
    int end = L;

    while (i < end && ((uintptr_t)(a + i) & 3u) != 0u) {
        a[i] = '0';
        ++i;
    }

    int remaining = end - i;
    size_t n32 = (size_t)(remaining >> 2);
    if (n32) {
        const int32_t fill32 = (int32_t)0x30303030;
        size_t vl = __riscv_vsetvl_e32m1(n32);
        vint32m1_t vfill = __riscv_vmv_v_x_i32m1(fill32, vl);
        while (n32 >= vl) {
            __riscv_vse32_v_i32m1((int32_t *)(a + i), vfill, vl);
            i += (int)(vl << 2);
            n32 -= vl;
        }
        if (n32) {
            size_t tl = __riscv_vsetvl_e32m1(n32);
            vint32m1_t tfill = __riscv_vmv_v_x_i32m1(fill32, tl);
            __riscv_vse32_v_i32m1((int32_t *)(a + i), tfill, tl);
            i += (int)(tl << 2);
        }
    }

    while (i < end) {
        a[i] = '0';
        ++i;
    }

    a[L] = '\0';
}

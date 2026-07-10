/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1423
 * Dataset record id: teacher::codenet_32f83bc81e8ddd42_simple_seed::grounded_direct_v1
 * sample_id: codenet_32f83bc81e8ddd42_simple_seed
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
void simple_seed(int *s, const int *temp, int n, int p, int c) {
    for (int j = 0; j < p; ++j) {
        s[n - p - c + j + 2] = temp[n - p + j + 2];
    }
    for (int j = 0; j < c; ++j) {
        s[n - c + 1 + j] = temp[n - p - c + j + 2];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *s, const int *temp, int n, int p, int c)
{
    if (p > 0) {
        int *dst = s + (n - p - c + 2);
        const int *src = temp + (n - p + 2);

        uintptr_t dst_addr = (uintptr_t)dst;
        uintptr_t src_addr = (uintptr_t)src;
        size_t bytes = (size_t)p * sizeof(int);

        if (dst_addr > src_addr && dst_addr < src_addr + bytes) {
            for (int j = 0; j < p; ++j)
                dst[j] = src[j];
        } else {
            int j = 0;
            while (j < p) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(p - j));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + j), vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + j), v, vl);
                j += (int)vl;
            }
        }
    }

    if (c > 0) {
        int *dst = s + (n - c + 1);
        const int *src = temp + (n - p - c + 2);

        uintptr_t dst_addr = (uintptr_t)dst;
        uintptr_t src_addr = (uintptr_t)src;
        size_t bytes = (size_t)c * sizeof(int);

        if (dst_addr > src_addr && dst_addr < src_addr + bytes) {
            for (int j = 0; j < c; ++j)
                dst[j] = src[j];
        } else {
            int j = 0;
            while (j < c) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + j), vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + j), v, vl);
                j += (int)vl;
            }
        }
    }
}

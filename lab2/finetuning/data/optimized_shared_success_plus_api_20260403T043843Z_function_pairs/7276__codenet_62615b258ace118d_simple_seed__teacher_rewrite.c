/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7276
 * Dataset record id: teacher::codenet_62615b258ace118d_simple_seed::grounded_direct_v1
 * sample_id: codenet_62615b258ace118d_simple_seed
 * split: test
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
void shuffle(const int *array, int *sarray, int n, int p, int c) {
    if (n <= 0 || p < 1 || c < 0 || p - 1 + c > n) return;
    for (int i = 0; i < n; ++i) {
        if (i < c) {
            sarray[i] = array[p - 1 + i];
        } else if (i < p - 1 + c) {
            sarray[i] = array[i - c];
        } else {
            sarray[i] = array[i];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shuffle(const int *array, int *sarray, int n, int p, int c)
{
    if (n <= 0 || p < 1 || c < 0 || p - 1 + c > n) return;

    __UINTPTR_TYPE__ src_addr = (__UINTPTR_TYPE__)(const void *)array;
    __UINTPTR_TYPE__ dst_addr = (__UINTPTR_TYPE__)(void *)sarray;
    __UINTPTR_TYPE__ bytes = (__UINTPTR_TYPE__)n * (__UINTPTR_TYPE__)sizeof(int);
    if (src_addr < dst_addr + bytes && dst_addr < src_addr + bytes) {
        for (int i = 0; i < n; ++i) {
            if (i < c) {
                sarray[i] = array[p - 1 + i];
            } else if (i < p - 1 + c) {
                sarray[i] = array[i - c];
            } else {
                sarray[i] = array[i];
            }
        }
        return;
    }

    const __INT32_TYPE__ *src32 = (const __INT32_TYPE__ *)array;
    __INT32_TYPE__ *dst32 = (__INT32_TYPE__ *)sarray;

    const int shift = p - 1;

    int remaining1 = c;
    const __INT32_TYPE__ *src1 = src32 + shift;
    __INT32_TYPE__ *dst1 = dst32;
    while (remaining1 > 0) {
        __SIZE_TYPE__ vl = __riscv_vsetvl_e32m8((__SIZE_TYPE__)remaining1);
        vint32m8_t v = __riscv_vle32_v_i32m8(src1, vl);
        __riscv_vse32_v_i32m8(dst1, v, vl);
        src1 += vl;
        dst1 += vl;
        remaining1 -= (int)vl;
    }

    int remaining2 = shift;
    const __INT32_TYPE__ *src2 = src32;
    __INT32_TYPE__ *dst2 = dst32 + c;
    while (remaining2 > 0) {
        __SIZE_TYPE__ vl = __riscv_vsetvl_e32m8((__SIZE_TYPE__)remaining2);
        vint32m8_t v = __riscv_vle32_v_i32m8(src2, vl);
        __riscv_vse32_v_i32m8(dst2, v, vl);
        src2 += vl;
        dst2 += vl;
        remaining2 -= (int)vl;
    }

    const int start3 = shift + c;
    int remaining3 = n - start3;
    const __INT32_TYPE__ *src3 = src32 + start3;
    __INT32_TYPE__ *dst3 = dst32 + start3;
    while (remaining3 > 0) {
        __SIZE_TYPE__ vl = __riscv_vsetvl_e32m8((__SIZE_TYPE__)remaining3);
        vint32m8_t v = __riscv_vle32_v_i32m8(src3, vl);
        __riscv_vse32_v_i32m8(dst3, v, vl);
        src3 += vl;
        dst3 += vl;
        remaining3 -= (int)vl;
    }
}

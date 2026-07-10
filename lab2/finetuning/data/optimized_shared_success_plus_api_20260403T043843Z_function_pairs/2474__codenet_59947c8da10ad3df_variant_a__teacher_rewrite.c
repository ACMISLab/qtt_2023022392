/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2474
 * Dataset record id: teacher::codenet_59947c8da10ad3df_variant_a::grounded_direct_v1
 * sample_id: codenet_59947c8da10ad3df_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_retry_fission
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
void odd_even_sort_int(int *arr, int size) {
    if (arr == 0 || size <= 1) {
        return;
    }
    int sorted = 0;
    while (!sorted) {
        sorted = 1;
        for (int i = 1; i < size - 1; i += 2) {
            if (arr[i] > arr[i + 1]) {
                int tmp = arr[i];
                arr[i] = arr[i + 1];
                arr[i + 1] = tmp;
                sorted = 0;
            }
        }
        for (int i = 0; i < size - 1; i += 2) {
            if (arr[i] > arr[i + 1]) {
                int tmp = arr[i];
                arr[i] = arr[i + 1];
                arr[i + 1] = tmp;
                sorted = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void odd_even_sort_int(int *arr, int size)
{
    if (arr == 0 || size <= 1) {
        return;
    }

    int sorted = 0;
    while (!sorted) {
        sorted = 1;

        for (int start = 1; start >= 0; --start) {
            int pairs = (size - start) / 2;
            if (pairs <= 0) {
                continue;
            }

            int p = 0;
            while (p < pairs) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - p));
                int32_t *base = (int32_t *)(arr + start + 2 * p);
                vint32m1x2_t vseg = __riscv_vlseg2e32_v_i32m1x2((const int32_t *)base, vl);
                vint32m1_t va = vseg.__val[0];
                vint32m1_t vb = vseg.__val[1];

                vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(va, vb, vl);
                if (__riscv_vcpop_m_b32(m, vl) != 0) {
                    sorted = 0;
                }

                vint32m1_t vmin = __riscv_vmin_vv_i32m1(va, vb, vl);
                vint32m1_t vmax = __riscv_vmax_vv_i32m1(va, vb, vl);
                __riscv_vsseg2e32_v_i32m1x2(base, (vint32m1x2_t){vmin, vmax}, vl);
                p += (int)vl;
            }
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6283
 * Dataset record id: teacher::codenet_ea198b25ad222a0d_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ea198b25ad222a0d_simple_seed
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
int partition_by_pivot(int *restrict array, int n, int pivot) {
    int i = 0;
    int j = n - 1;

    while (i < j) {
        while (i < j && array[i] < pivot) {
            ++i;
        }
        while (i < j && array[j] > pivot) {
            --j;
        }
        if (i < j) {
            int tmp = array[i];
            array[i] = array[j];
            array[j] = tmp;
            ++i;
            --j;
        }
    }

    return j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_by_pivot(int *restrict array, int n, int pivot)
{
    int i = 0;
    int j = n - 1;

    while (i < j) {
        while (i < j) {
            int remaining = j - i;
            if (remaining <= 0) {
                break;
            }
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(array + i), vl);
            vbool32_t m = __riscv_vmsge_vx_i32m1_b32(v, pivot, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first < 0) {
                i += (int)vl;
            } else {
                i += (int)first;
                break;
            }
        }

        while (i < j) {
            int remaining = j - i;
            if (remaining <= 0) {
                break;
            }
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            const ptrdiff_t stride = -(ptrdiff_t)sizeof(int32_t);
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(array + j), stride, vl);
            vbool32_t m = __riscv_vmsle_vx_i32m1_b32(v, pivot, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first < 0) {
                j -= (int)vl;
            } else {
                j -= (int)first;
                break;
            }
        }

        if (i < j) {
            int tmp = array[i];
            array[i] = array[j];
            array[j] = tmp;
            ++i;
            --j;
        }
    }

    return j;
}

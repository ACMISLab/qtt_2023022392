/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4756
 * Dataset record id: teacher::codenet_b9115e81fe5a3e9e_simple_seed::grounded_direct_v1
 * sample_id: codenet_b9115e81fe5a3e9e_simple_seed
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
void merge_split_sorted(int *first1, int size1, int *first2, int size2, int *result) {
    int i = 0;
    int j = 0;
    int index = 0;

    while (i < size1 || j < size2) {
        if (i < size1 && (j >= size2 || first1[i] <= first2[j])) {
            result[index] = first1[i];
            ++i;
            ++index;
        } else {
            result[index] = first2[j];
            ++j;
            ++index;
        }
    }

    for (i = 0; i < size1; ++i) {
        first1[i] = result[i];
    }
    for (j = 0; j < size2; ++j) {
        first2[j] = result[size1 + j];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void merge_split_sorted(int *first1, int size1, int *first2, int size2, int *result)
{
    int i = 0;
    int j = 0;
    int index = 0;

    while (i < size1 && j < size2) {
        if (first1[i] <= first2[j]) {
            int key = first2[j];
            int lo = i;
            int hi = size1;
            while (lo < hi) {
                int mid = lo + ((hi - lo) >> 1);
                if (first1[mid] <= key) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            int run = lo - i;

            int k = 0;
            while (k < run) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(run - k));
                vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(first1 + i + k), vl);
                __riscv_vse32_v_i32m8((int32_t *)(result + index + k), v, vl);
                k += (int)vl;
            }

            i += run;
            index += run;
        } else {
            int pivot = first1[i];
            int lo = j;
            int hi = size2;
            while (lo < hi) {
                int mid = lo + ((hi - lo) >> 1);
                if (first2[mid] < pivot) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            int run = lo - j;

            int k = 0;
            while (k < run) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(run - k));
                vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(first2 + j + k), vl);
                __riscv_vse32_v_i32m8((int32_t *)(result + index + k), v, vl);
                k += (int)vl;
            }

            j += run;
            index += run;
        }
    }

    if (i < size1) {
        int run = size1 - i;
        int k = 0;
        while (k < run) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(run - k));
            vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(first1 + i + k), vl);
            __riscv_vse32_v_i32m8((int32_t *)(result + index + k), v, vl);
            k += (int)vl;
        }
        index += run;
    } else if (j < size2) {
        int run = size2 - j;
        int k = 0;
        while (k < run) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(run - k));
            vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(first2 + j + k), vl);
            __riscv_vse32_v_i32m8((int32_t *)(result + index + k), v, vl);
            k += (int)vl;
        }
        index += run;
    }

    {
        int off = 0;
        while (off < size1) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(size1 - off));
            vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(result + off), vl);
            __riscv_vse32_v_i32m8((int32_t *)(first1 + off), v, vl);
            off += (int)vl;
        }
    }
    {
        int off = 0;
        while (off < size2) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(size2 - off));
            vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(result + size1 + off), vl);
            __riscv_vse32_v_i32m8((int32_t *)(first2 + off), v, vl);
            off += (int)vl;
        }
    }
}

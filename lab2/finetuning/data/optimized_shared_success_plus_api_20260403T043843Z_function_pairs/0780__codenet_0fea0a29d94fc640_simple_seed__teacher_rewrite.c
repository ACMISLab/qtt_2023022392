/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0780
 * Dataset record id: teacher::codenet_0fea0a29d94fc640_simple_seed::grounded_direct_v1
 * sample_id: codenet_0fea0a29d94fc640_simple_seed
 * split: train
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
void merge_parts(int *first1, int size1, int *first2, int size2, int *result)
{
    int i = 0;
    int j = 0;
    int index;
    int total = size1 + size2;

    for (index = 0; index < total; ++index) {
        if (j >= size2 || (i < size1 && first1[i] <= first2[j])) {
            result[index] = first1[i];
            ++i;
        } else {
            result[index] = first2[j];
            ++j;
        }
    }

    for (index = 0; index < total; ++index) {
        if (index < size1) {
            first1[index] = result[index];
        } else {
            first2[index - size1] = result[index];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void merge_parts(int *first1, int size1, int *first2, int size2, int *result)
{
    int i = 0;
    int j = 0;
    int index = 0;
    int total = size1 + size2;

    if (total <= 0) {
        return;
    }

    while (i < size1 && j < size2) {
        if (first1[i] <= first2[j]) {
            int32_t pivot = (int32_t)first2[j];
            int start = i;
            while (i < size1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(size1 - i));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(first1 + i), vl);
                vbool32_t m = __riscv_vmsle_vx_i32m1_b32(v, pivot, vl);
                size_t cnt = __riscv_vcpop_m_b32(m, vl);
                i += (int)cnt;
                if (cnt < vl) {
                    break;
                }
            }

            int len = i - start;
            const int32_t *src = (const int32_t *)(first1 + start);
            int32_t *dst = (int32_t *)(result + index);
            int off = 0;
            while (off < len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
                vint32m1_t v = __riscv_vle32_v_i32m1(src + off, vl);
                __riscv_vse32_v_i32m1(dst + off, v, vl);
                off += (int)vl;
            }
            index += len;
        } else {
            int32_t pivot = (int32_t)first1[i];
            int start = j;
            while (j < size2) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(size2 - j));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(first2 + j), vl);
                vbool32_t m = __riscv_vmslt_vx_i32m1_b32(v, pivot, vl);
                size_t cnt = __riscv_vcpop_m_b32(m, vl);
                j += (int)cnt;
                if (cnt < vl) {
                    break;
                }
            }

            int len = j - start;
            const int32_t *src = (const int32_t *)(first2 + start);
            int32_t *dst = (int32_t *)(result + index);
            int off = 0;
            while (off < len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
                vint32m1_t v = __riscv_vle32_v_i32m1(src + off, vl);
                __riscv_vse32_v_i32m1(dst + off, v, vl);
                off += (int)vl;
            }
            index += len;
        }
    }

    if (i < size1) {
        int len = size1 - i;
        const int32_t *src = (const int32_t *)(first1 + i);
        int32_t *dst = (int32_t *)(result + index);
        int off = 0;
        while (off < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + off, vl);
            __riscv_vse32_v_i32m1(dst + off, v, vl);
            off += (int)vl;
        }
        index += len;
    } else if (j < size2) {
        int len = size2 - j;
        const int32_t *src = (const int32_t *)(first2 + j);
        int32_t *dst = (int32_t *)(result + index);
        int off = 0;
        while (off < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + off, vl);
            __riscv_vse32_v_i32m1(dst + off, v, vl);
            off += (int)vl;
        }
        index += len;
    }

    {
        int copied = 0;
        while (copied < size1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(size1 - copied));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(result + copied), vl);
            __riscv_vse32_v_i32m1((int32_t *)(first1 + copied), v, vl);
            copied += (int)vl;
        }
    }

    {
        int copied = 0;
        while (copied < size2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(size2 - copied));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(result + size1 + copied), vl);
            __riscv_vse32_v_i32m1((int32_t *)(first2 + copied), v, vl);
            copied += (int)vl;
        }
    }
}

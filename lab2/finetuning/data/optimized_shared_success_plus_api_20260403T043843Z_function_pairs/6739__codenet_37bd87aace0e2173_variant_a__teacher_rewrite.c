/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6739
 * Dataset record id: teacher::codenet_37bd87aace0e2173_variant_a::grounded_direct_v1
 * sample_id: codenet_37bd87aace0e2173_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int find_strided_mirror_blocks(const int *arr, int n, int index, int stride, int *block_len)
{
    if (arr == 0 || block_len == 0 || n <= 0 || index < 0 || index >= n || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        block_len[i] = 0;
    }

    int anchor = arr[index];
    int best = 1;
    int max_offset = n - 1 - 2 * index;
    if (max_offset < 0) {
        max_offset = 0;
    }

    for (int offset = 0; offset <= max_offset; offset += stride) {
        int right_base = n - 1 - index - offset;
        if (right_base <= index) {
            break;
        }

        if (arr[right_base] != anchor) {
            continue;
        }

        int len = offset + 1;
        int equal = 1;
        int diff_sum = 0;
        const int *left_ptr = arr + index;
        const int *right_ptr = arr + right_base;

        for (int k = 0; k < len; ++k) {
            int lv = *(left_ptr + k);
            int rv = *(right_ptr - k);
            diff_sum += lv - rv;
            if (lv != rv) {
                equal = 0;
                break;
            }
        }

        if (equal && diff_sum == 0) {
            block_len[right_base] = len;
            if (len + 2 > best) {
                best = len + 2;
            }
        }
    }

    int matched = 0;
    int weighted = 0;
    for (int i = 0; i < n; i += stride) {
        if (block_len[i] > 0) {
            matched += 1;
            weighted += block_len[i] * arr[i];
        } else if (arr[i] == anchor) {
            weighted -= 1;
        }
    }

    if (matched == 0) {
        return 1;
    }
    if (weighted < 0 && best > 1) {
        best -= 1;
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_strided_mirror_blocks(const int *arr, int n, int index, int stride, int *block_len)
{
    if (arr == 0 || block_len == 0 || n <= 0 || index < 0 || index >= n || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(block_len + i), vz, vl);
        i += (int)vl;
    }

    int anchor = arr[index];
    int best = 1;
    int max_offset = n - 1 - 2 * index;
    if (max_offset < 0) {
        max_offset = 0;
    }

    for (int offset = 0; offset <= max_offset; offset += stride) {
        int right_base = n - 1 - index - offset;
        if (right_base <= index) {
            break;
        }

        if (arr[right_base] != anchor) {
            continue;
        }

        int len = offset + 1;
        int equal = 1;
        int diff_sum = 0;
        const int *left_ptr = arr + index;
        const int *right_ptr = arr + right_base;

        for (int k = 0; k < len; ++k) {
            int lv = *(left_ptr + k);
            int rv = *(right_ptr - k);
            diff_sum += lv - rv;
            if (lv != rv) {
                equal = 0;
                break;
            }
        }

        if (equal && diff_sum == 0) {
            block_len[right_base] = len;
            if (len + 2 > best) {
                best = len + 2;
            }
        }
    }

    int matched = 0;
    int weighted = 0;
    for (int i = 0; i < n; i += stride) {
        if (block_len[i] > 0) {
            matched += 1;
            weighted += block_len[i] * arr[i];
        } else if (arr[i] == anchor) {
            weighted -= 1;
        }
    }

    if (matched == 0) {
        return 1;
    }
    if (weighted < 0 && best > 1) {
        best -= 1;
    }

    return best;
}

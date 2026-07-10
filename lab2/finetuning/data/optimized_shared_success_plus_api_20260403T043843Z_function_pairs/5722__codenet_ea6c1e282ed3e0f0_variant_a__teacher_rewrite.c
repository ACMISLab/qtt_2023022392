/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5722
 * Dataset record id: teacher::codenet_ea6c1e282ed3e0f0_variant_a::grounded_direct_v1
 * sample_id: codenet_ea6c1e282ed3e0f0_variant_a
 * split: train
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
int insertion_sort_suffix_with_stride(char **records, int n, int offset, int *move_hist, int hist_stride)
{
    int i;
    int total_moves = 0;

    if (records == 0 || n <= 1) {
        return 0;
    }

    for (i = 1; i < n; ++i) {
        char *key = records[i];
        int j = i;

        while (j > 0) {
            const unsigned char *left = (const unsigned char *)records[j - 1] + offset;
            const unsigned char *right = (const unsigned char *)key + offset;

            while (*left != 0 && *right != 0 && *left == *right) {
                ++left;
                ++right;
            }

            if (*left <= *right) {
                break;
            }

            records[j] = records[j - 1];
            if (move_hist != 0 && hist_stride > 0) {
                move_hist[(j - 1) * hist_stride] += 1;
            }
            --j;
            ++total_moves;
        }

        records[j] = key;
    }

    return total_moves;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int insertion_sort_suffix_with_stride(char **records, int n, int offset, int *move_hist, int hist_stride)
{
    int total_moves = 0;

    if (records == 0 || n <= 1) {
        return 0;
    }

    for (int i = 1; i < n; ++i) {
        char *key = records[i];
        int j = i;

        while (j > 0) {
            const unsigned char *left = (const unsigned char *)records[j - 1] + offset;
            const unsigned char *right = (const unsigned char *)key + offset;

            while (*left != 0 && *right != 0 && *left == *right) {
                ++left;
                ++right;
            }

            if (*left <= *right) {
                break;
            }

            --j;
            ++total_moves;
        }

        if (j != i) {
            __builtin_memmove(&records[j + 1], &records[j], (size_t)(i - j) * sizeof(char *));
            records[j] = key;

            if (move_hist != 0 && hist_stride > 0) {
                int updates = i - j;
                int32_t *mh = (int32_t *)move_hist;

                if (hist_stride == 1) {
                    int32_t *base = mh + j;
                    for (int u = 0; u < updates; ) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(updates - u));
                        vint32m1_t v = __riscv_vle32_v_i32m1(base + u, vl);
                        v = __riscv_vadd_vx_i32m1(v, 1, vl);
                        __riscv_vse32_v_i32m1(base + u, v, vl);
                        u += (int)vl;
                    }
                } else {
                    ptrdiff_t byte_stride = (ptrdiff_t)hist_stride * (ptrdiff_t)sizeof(int32_t);
                    for (int u = 0; u < updates; ) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(updates - u));
                        int32_t *base = mh + (ptrdiff_t)(j + u) * (ptrdiff_t)hist_stride;

                        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                        v = __riscv_vadd_vx_i32m1(v, 1, vl);
                        __riscv_vsse32_v_i32m1(base, byte_stride, v, vl);

                        u += (int)vl;
                    }
                }
            }
        } else {
            records[j] = key;
        }
    }

    return total_moves;
}

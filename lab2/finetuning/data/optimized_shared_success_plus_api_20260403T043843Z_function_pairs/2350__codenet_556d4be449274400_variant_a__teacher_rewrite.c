/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2350
 * Dataset record id: teacher::codenet_556d4be449274400_variant_a::grounded_direct_v1
 * sample_id: codenet_556d4be449274400_variant_a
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
int select_strided_sorted_range(const int *input, int n, int stride, int low, int high, int *out, int out_cap, long long *inserted_sum)
{
    int used = 0;
    int i = 0;
    long long sum = 0;

    if (inserted_sum) {
        *inserted_sum = 0;
    }
    if (input == 0 || out == 0 || n <= 0 || out_cap <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (i < n) {
        int x = input[i];

        if (x >= low && x <= high) {
            int left = 0;
            int right = used;

            while (left < right) {
                int mid = left + (right - left) / 2;
                if (out[mid] <= x) {
                    left = mid + 1;
                } else {
                    right = mid;
                }
            }

            int pos = left;
            if (used < out_cap) {
                used++;
            } else if (pos >= out_cap) {
                i += stride;
                continue;
            }

            int j = used - 1;
            while (j > pos) {
                out[j] = out[j - 1];
                j--;
            }

            out[pos] = x;
            sum += (long long)x;
        }

        i += stride;
    }

    if (inserted_sum) {
        *inserted_sum = sum;
    }
    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_strided_sorted_range(const int *input, int n, int stride, int low, int high, int *out, int out_cap, long long *inserted_sum)
{
    int used = 0;
    int i = 0;
    long long sum = 0;

    if (inserted_sum) {
        *inserted_sum = 0;
    }
    if (input == 0 || out == 0 || n <= 0 || out_cap <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (i < n) {
        int x = input[i];

        if (x >= low && x <= high) {
            int pos = 0;
            int j = 0;
            while (j < used) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(used - j));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(out + j), vl);
                vbool32_t m = __riscv_vmsle_vx_i32m1_b32(v, x, vl);
                size_t cnt = __riscv_vcpop_m_b32(m, vl);
                pos += (int)cnt;
                if (cnt != vl) {
                    break;
                }
                j += (int)vl;
            }

            if (used < out_cap) {
                used++;
            } else if (pos >= out_cap) {
                i += stride;
                continue;
            }

            for (int k = used - 1; k > pos; --k) {
                out[k] = out[k - 1];
            }

            out[pos] = x;
            sum += (long long)x;
        }

        i += stride;
    }

    if (inserted_sum) {
        *inserted_sum = sum;
    }
    return used;
}

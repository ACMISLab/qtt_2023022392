/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6606
 * Dataset record id: teacher::codenet_00adaf479a8e2530_variant_a::grounded_direct_v1
 * sample_id: codenet_00adaf479a8e2530_variant_a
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
int closest_pair_sum_sorted_strided(const int *data, int n, int stride, int target, long long *residual) {
    if (data == 0 || n < 2 || stride <= 0) {
        if (residual) {
            *residual = 0;
        }
        return 0;
    }

    int left = 0;
    int right = n - 1;
    int best_sum = data[0] + data[stride];
    int best_diff = best_sum - target;
    if (best_diff < 0) {
        best_diff = -best_diff;
    }

    while (left < right) {
        int lv = *(data + left * stride);
        int rv = *(data + right * stride);
        int sum = lv + rv;
        int diff = sum - target;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff < best_diff || (diff == best_diff && sum < best_sum)) {
            best_diff = diff;
            best_sum = sum;
        }

        if (sum < target) {
            int prev = lv;
            left++;
            while (left < right && *(data + left * stride) == prev) {
                left++;
            }
        } else if (sum > target) {
            int prev = rv;
            right--;
            while (left < right && *(data + right * stride) == prev) {
                right--;
            }
        } else {
            best_sum = sum;
            break;
        }
    }

    if (residual) {
        int i = 0;
        long long acc = 0;
        while (i < n) {
            int v = *(data + i * stride);
            if (v >= target) {
                acc += (long long)(v - target);
            } else {
                acc += (long long)(target - v);
            }

            if ((v & 1) == 0 && i + 1 < n) {
                i += 2;
            } else {
                i += 1;
            }
        }
        *residual = acc;
    }

    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int closest_pair_sum_sorted_strided(const int *data, int n, int stride, int target, long long *residual)
{
    if (data == 0 || n < 2 || stride <= 0) {
        if (residual) {
            *residual = 0;
        }
        return 0;
    }

    int left = 0;
    int right = n - 1;
    int best_sum = data[0] + data[stride];
    int best_diff = best_sum - target;
    if (best_diff < 0) {
        best_diff = -best_diff;
    }

    while (left < right) {
        int lv = *(data + left * stride);
        int rv = *(data + right * stride);
        int sum = lv + rv;
        int diff = sum - target;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff < best_diff || (diff == best_diff && sum < best_sum)) {
            best_diff = diff;
            best_sum = sum;
        }

        if (sum < target) {
            int prev = lv;
            left++;
            while (left < right && *(data + left * stride) == prev) {
                left++;
            }
        } else if (sum > target) {
            int prev = rv;
            right--;
            while (left < right && *(data + right * stride) == prev) {
                right--;
            }
        } else {
            best_sum = sum;
            break;
        }
    }

    if (residual) {
        int64_t diff_buf[256];
        int buf_count = 0;
        int i = 0;

        size_t vlmax = __riscv_vsetvlmax_e64m1();
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

        while (i < n) {
            int v = *(data + i * stride);
            diff_buf[buf_count++] = (v >= target) ? (int64_t)(v - target) : (int64_t)(target - v);

            if ((v & 1) == 0 && i + 1 < n) {
                i += 2;
            } else {
                i += 1;
            }

            if (buf_count == 256) {
                int off = 0;
                while (off < 256) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(256 - off));
                    vint64m1_t vd = __riscv_vle64_v_i64m1(diff_buf + off, vl);
                    vacc = __riscv_vadd_vv_i64m1(vacc, vd, vl);
                    off += (int)vl;
                }
                buf_count = 0;
            }
        }

        long long tail = 0;
        for (int j = 0; j < buf_count; ++j) {
            tail += (long long)diff_buf[j];
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
        int64_t vec_sum = 0;
        __riscv_vse64_v_i64m1(&vec_sum, vred, 1);

        *residual = (long long)vec_sum + tail;
    }

    return best_sum;
}

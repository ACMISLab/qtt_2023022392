/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1914
 * Dataset record id: teacher::codenet_44a45b3a526f73d8_variant_a::grounded_direct_v1
 * sample_id: codenet_44a45b3a526f73d8_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long long shell_sort_clamp_checksum(int *arr, int n, int initial_gap, int clamp_low, int clamp_high) {
    if (arr == 0 || n <= 0 || initial_gap <= 0 || clamp_low > clamp_high) {
        return 0;
    }

    long long checksum = 0;
    int gap = initial_gap;
    if (gap >= n) {
        gap = n / 2;
    }
    if (gap <= 0) {
        gap = 1;
    }

    while (gap > 0) {
        int i = gap;
        while (i < n) {
            int v = arr[i];
            if (v < clamp_low) {
                v = clamp_low;
            } else if (v > clamp_high) {
                v = clamp_high;
            }

            int j = i - gap;
            while (j >= 0 && arr[j] > v) {
                arr[j + gap] = arr[j];
                j -= gap;
            }
            arr[j + gap] = v;
            checksum += (long long)v;
            ++i;
        }

        if (gap == 1) {
            break;
        }
        gap /= 2;
        if (gap == 0) {
            gap = 1;
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long shell_sort_clamp_checksum(int *arr, int n, int initial_gap, int clamp_low, int clamp_high)
{
    if (arr == 0 || n <= 0 || initial_gap <= 0 || clamp_low > clamp_high) {
        return 0;
    }

    long long checksum = 0;
    int gap = initial_gap;
    if (gap >= n) {
        gap = n / 2;
    }
    if (gap <= 0) {
        gap = 1;
    }

    while (gap > 0) {
        if (gap == 1) {
            for (int i = 1; i < n; ++i) {
                int v = arr[i];
                if (v < clamp_low) {
                    v = clamp_low;
                } else if (v > clamp_high) {
                    v = clamp_high;
                }

                int pos = i;
                while (pos > 0 && arr[pos - 1] > v) {
                    --pos;
                }

                int move = i - pos;
                while (move > 0) {
                    size_t vl = __riscv_vsetvl_e32m8((size_t)move);
                    int chunk_start = pos + move - (int)vl;
                    vint32m8_t t = __riscv_vle32_v_i32m8((const int32_t *)(arr + chunk_start), vl);
                    __riscv_vse32_v_i32m8((int32_t *)(arr + chunk_start + 1), t, vl);
                    move -= (int)vl;
                }

                arr[pos] = v;
                checksum += (long long)v;
            }
            break;
        } else {
            for (int i = gap; i < n; ++i) {
                int v = arr[i];
                if (v < clamp_low) {
                    v = clamp_low;
                } else if (v > clamp_high) {
                    v = clamp_high;
                }

                int j = i - gap;
                while (j >= 0 && arr[j] > v) {
                    arr[j + gap] = arr[j];
                    j -= gap;
                }
                arr[j + gap] = v;
                checksum += (long long)v;
            }

            gap /= 2;
            if (gap == 0) {
                gap = 1;
            }
        }
    }

    return checksum;
}

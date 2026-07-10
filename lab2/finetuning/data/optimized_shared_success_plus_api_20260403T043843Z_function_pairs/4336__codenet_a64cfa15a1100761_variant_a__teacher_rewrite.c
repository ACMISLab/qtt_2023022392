/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4336
 * Dataset record id: teacher::codenet_a64cfa15a1100761_variant_a::grounded_direct_v1
 * sample_id: codenet_a64cfa15a1100761_variant_a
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
int selective_stride_reduce(int *arr, int n, int stride, int gate)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int i = 0;
    int reduced = 0;

    while (i < n) {
        int v = arr[i];

        if (v >= gate) {
            int j = i - stride;
            while (j >= 0) {
                int candidate = arr[j] + (v - gate);
                if (candidate > arr[i]) {
                    arr[i] = candidate;
                    v = candidate;
                }
                if (arr[j] >= v) {
                    break;
                }
                j -= stride;
            }
            reduced += v;
            i += stride;
        } else {
            if (i + 1 < n && arr[i + 1] > v) {
                arr[i] = (arr[i + 1] + v) / 2;
            } else if (i > 0 && arr[i - 1] > v) {
                arr[i] = (arr[i - 1] + v) / 2;
            }
            reduced += arr[i];
            i += 1;
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

int selective_stride_reduce(int *arr, int n, int stride, int gate)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    int reduced_scalar = 0;

    int i = 0;
    while (i < n) {
        int v = arr[i];

        if (v >= gate) {
            int j = i - stride;
            while (j >= 0) {
                int candidate = arr[j] + (v - gate);
                if (candidate > arr[i]) {
                    arr[i] = candidate;
                    v = candidate;
                }
                if (arr[j] >= v) {
                    break;
                }
                j -= stride;
            }
            reduced_scalar += v;
            i += stride;
        } else {
            int run_start = i;
            while (i < n && arr[i] < gate) {
                int cur = arr[i];
                if (i + 1 < n && arr[i + 1] > cur) {
                    arr[i] = (arr[i + 1] + cur) / 2;
                } else if (i > 0 && arr[i - 1] > cur) {
                    arr[i] = (arr[i - 1] + cur) / 2;
                }
                i += 1;
            }
            int run_end = i;

            for (int p = run_start; p < run_end;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(run_end - p));
                vint32m1_t vseg = __riscv_vle32_v_i32m1((const int32_t *)(arr + p), vl);
                vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vseg, vl);
                p += (int)vl;
            }
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    int reduced_vec = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax));

    return reduced_scalar + reduced_vec;
}

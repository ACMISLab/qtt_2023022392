/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0557
 * Dataset record id: teacher::codenet_12e697941200c0b9_variant_a::grounded_direct_v1
 * sample_id: codenet_12e697941200c0b9_variant_a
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
int sieve_inspired_stride_reduce(const int *arr, int n, int threshold, int stride, unsigned char *blocked, int *running) {
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        blocked[i] = 0;
    }

    for (int p = 2; p <= n / p; ++p) {
        int probe = p - 1;
        if (blocked[probe] == 0) {
            for (int j = p * p; j <= n; j += p) {
                int idx = j - 1;
                if (arr[idx] > threshold) {
                    blocked[idx] = 1;
                }
            }
        }
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        if ((i % stride) == 0) {
            if (blocked[i] == 0) {
                total += arr[i];
            } else {
                total -= arr[i] / 2;
            }
        } else if (blocked[i] != 0 && arr[i] < threshold) {
            total += arr[i];
        }
        running[i] = total;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_inspired_stride_reduce(const int *arr, int n, int threshold, int stride, unsigned char *blocked, int *running)
{
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        blocked[i] = 0;
    }

    for (int p = 2; p <= n / p; ++p) {
        int probe = p - 1;
        if (blocked[probe] == 0) {
            int start_j = p * p;
            int idx0 = start_j - 1;
            int count = (n - start_j) / p + 1;
            ptrdiff_t byte_stride = (ptrdiff_t)p * (ptrdiff_t)sizeof(int);
            ptrdiff_t byte_stride_u8 = (ptrdiff_t)p;

            for (int done = 0; done < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - done));
                int base_idx = idx0 + done * p;
                vint32m1_t vals = __riscv_vlse32_v_i32m1(arr + base_idx, byte_stride, vl);
                vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(vals, threshold, vl);
                vuint8mf4_t ones = __riscv_vmv_v_x_u8mf4(1, vl);
                __riscv_vsse8_v_u8mf4_m(gt, blocked + base_idx, byte_stride_u8, ones, vl);
                done += (int)vl;
            }
        }
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        if ((i % stride) == 0) {
            if (blocked[i] == 0) {
                total += arr[i];
            } else {
                total -= arr[i] / 2;
            }
        } else if (blocked[i] != 0 && arr[i] < threshold) {
            total += arr[i];
        }

        running[i] = total;
    }

    return total;
}

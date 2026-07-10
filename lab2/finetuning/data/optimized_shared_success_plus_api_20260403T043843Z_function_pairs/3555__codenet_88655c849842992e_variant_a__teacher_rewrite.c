/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3555
 * Dataset record id: teacher::codenet_88655c849842992e_variant_a::grounded_direct_v1
 * sample_id: codenet_88655c849842992e_variant_a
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
long long stride_conditional_reduce(int *arr, int n, unsigned char *mask) {
    if (arr == 0 || mask == 0 || n <= 1) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 0;
    }

    long long penalty_sum = 0;

    for (int i = 1; i < n; ++i) {
        if (mask[i] != 0) {
            continue;
        }

        int pivot = arr[i];
        if (pivot <= 0) {
            mask[i] = 1;
            continue;
        }

        int step_penalty = (pivot % (i + 3)) + 1;

        for (int j = i + i; j < n; j += i) {
            if (arr[j] > pivot) {
                int old = arr[j];
                arr[j] -= step_penalty;
                if (arr[j] < pivot) {
                    arr[j] = pivot;
                }
                penalty_sum += (long long)(old - arr[j]);
            } else if (arr[j] < 0) {
                mask[j] = 1;
            }
        }

        if ((pivot & 1) == 0) {
            for (int j = i + 1; j < n; j += (i + 1)) {
                if (arr[j] == pivot) {
                    mask[j] = 1;
                }
            }
        }
    }

    long long kept_sum = 0;
    for (int i = 1; i < n; ++i) {
        if (mask[i] == 0) {
            kept_sum += (long long)arr[i];
        }
    }

    return kept_sum - penalty_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_conditional_reduce(int *arr, int n, unsigned char *mask)
{
    if (arr == 0 || mask == 0 || n <= 1) {
        return 0;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(mask + i, vz, vl);
        i += (int)vl;
    }

    long long penalty_sum = 0;

    for (int i = 1; i < n; ++i) {
        if (mask[i] != 0) {
            continue;
        }

        int pivot = arr[i];
        if (pivot <= 0) {
            mask[i] = 1;
            continue;
        }

        int step_penalty = (pivot % (i + 3)) + 1;

        for (int j = i + i; j < n; j += i) {
            if (arr[j] > pivot) {
                int old = arr[j];
                arr[j] -= step_penalty;
                if (arr[j] < pivot) {
                    arr[j] = pivot;
                }
                penalty_sum += (long long)(old - arr[j]);
            } else if (arr[j] < 0) {
                mask[j] = 1;
            }
        }

        if ((pivot & 1) == 0) {
            for (int j = i + 1; j < n; j += (i + 1)) {
                if (arr[j] == pivot) {
                    mask[j] = 1;
                }
            }
        }
    }

    int64_t compact[(size_t)(n - 1)];
    int compact_count = 0;
    for (int i = 1; i < n; ++i) {
        if (mask[i] == 0) {
            compact[compact_count++] = (int64_t)arr[i];
        }
    }

    int64_t kept_sum = 0;
    if (compact_count > 0) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)compact_count);
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

        for (int i = 0; i < compact_count;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(compact_count - i));
            vint64m1_t v = __riscv_vle64_v_i64m1(compact + i, vl);
            vacc = __riscv_vadd_vv_i64m1(vacc, v, vl);
            i += (int)vl;
        }

        (void)__riscv_vsetvl_e64m1(vlmax);
        vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t v_sum = __riscv_vredsum_vs_i64m1_i64m1(vacc, v0, vlmax);
        (void)__riscv_vsetvl_e64m1(1);
        __riscv_vse64_v_i64m1(&kept_sum, v_sum, 1);
    }

    return (long long)kept_sum - penalty_sum;
}

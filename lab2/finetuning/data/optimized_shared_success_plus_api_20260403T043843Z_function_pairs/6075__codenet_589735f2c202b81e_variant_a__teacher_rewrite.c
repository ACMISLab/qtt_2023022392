/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6075
 * Dataset record id: teacher::codenet_589735f2c202b81e_variant_a::whitelist_strict_v1
 * sample_id: codenet_589735f2c202b81e_variant_a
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
int rebalance_partition_and_reduce(int *x, int n, int pivot_index, int stride, long long *reduced_sum) {
    if (reduced_sum) {
        *reduced_sum = 0;
    }
    if (x == 0 || n <= 0 || pivot_index < 0 || pivot_index >= n || stride <= 0) {
        return -1;
    }

    int pivot = x[pivot_index];
    int i = 0;
    int j = n - 1;
    long long ge_sum = 0;
    long long lt_sum = 0;

    while (i < j) {
        while (i < j && i < n && x[i] >= pivot) {
            if ((i % stride) == 0) {
                ge_sum += x[i];
            }
            i++;
        }
        while (i < j && j >= 0 && x[j] < pivot) {
            if ((j % stride) == 0) {
                lt_sum += x[j];
            }
            j--;
        }
        if (i < j) {
            int tmp = x[i];
            x[i] = x[j];
            x[j] = tmp;

            if (((i + j) & 1) == 0) {
                x[i] -= (x[i] > pivot);
            } else {
                x[j] += (x[j] < pivot);
            }
        }
    }

    int k = stride - 1;
    while (k < n) {
        int *slot = x + k;
        if (*slot > pivot) {
            ge_sum += *slot;
            *slot -= 1;
        } else {
            lt_sum += *slot;
            *slot += 1;
        }
        k += stride;
    }

    if (reduced_sum) {
        *reduced_sum = ge_sum - lt_sum;
    }
    return i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_partition_and_reduce(int *x, int n, int pivot_index, int stride, long long *reduced_sum) {
    if (reduced_sum) {
        *reduced_sum = 0;
    }
    if (x == 0 || n <= 0 || pivot_index < 0 || pivot_index >= n || stride <= 0) {
        return -1;
    }

    int pivot = x[pivot_index];
    int i = 0;
    int j = n - 1;
    long long ge_sum = 0;
    long long lt_sum = 0;

    while (i < j) {
        while (i < j && i < n && x[i] >= pivot) {
            if ((i % stride) == 0) {
                ge_sum += x[i];
            }
            i++;
        }
        while (i < j && j >= 0 && x[j] < pivot) {
            if ((j % stride) == 0) {
                lt_sum += x[j];
            }
            j--;
        }
        if (i < j) {
            int tmp = x[i];
            x[i] = x[j];
            x[j] = tmp;

            if (((i + j) & 1) == 0) {
                x[i] -= (x[i] > pivot);
            } else {
                x[j] += (x[j] < pivot);
            }
        }
    }

    int k = stride - 1;
    if (k < n) {
        int remaining = ((n - 1 - k) / stride) + 1;
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        vint64m2_t vge_acc = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t vlt_acc = __riscv_vmv_v_x_i64m2(0, vl);

        while (remaining >= (int)vl) {
            vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(x + k), byte_stride, vl);
            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vx, pivot, vl);

            vint32m1_t vdec = __riscv_vsub_vx_i32m1(vx, 1, vl);
            vint32m1_t vinc = __riscv_vadd_vx_i32m1(vx, 1, vl);
            vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vinc, vdec, m_gt, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(x + k), byte_stride, vnew, vl);

            vint32m1_t vge = __riscv_vmerge_vvm_i32m1(vzero32, vx, m_gt, vl);
            vint32m1_t vlt = __riscv_vmerge_vvm_i32m1(vx, vzero32, m_gt, vl);

            vint64m2_t vge64 = __riscv_vsext_vf2_i64m2(vge, vl);
            vint64m2_t vlt64 = __riscv_vsext_vf2_i64m2(vlt, vl);
            vge_acc = __riscv_vadd_vv_i64m2(vge_acc, vge64, vl);
            vlt_acc = __riscv_vadd_vv_i64m2(vlt_acc, vlt64, vl);

            k += (int)vl * stride;
            remaining -= (int)vl;
        }

        {
            vint64m1_t vacc0 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vge_red = __riscv_vredsum_vs_i64m2_i64m1(vge_acc, vacc0, vl);
            vint64m1_t vlt_red = __riscv_vredsum_vs_i64m2_i64m1(vlt_acc, vacc0, vl);
            int64_t tmp;

            __riscv_vse64_v_i64m1(&tmp, vge_red, 1);
            ge_sum += (long long)tmp;
            __riscv_vse64_v_i64m1(&tmp, vlt_red, 1);
            lt_sum += (long long)tmp;
        }

        while (remaining > 0) {
            int *slot = x + k;
            int v = *slot;
            if (v > pivot) {
                ge_sum += v;
                *slot = v - 1;
            } else {
                lt_sum += v;
                *slot = v + 1;
            }
            k += stride;
            --remaining;
        }
    }

    if (reduced_sum) {
        *reduced_sum = ge_sum - lt_sum;
    }
    return i;
}

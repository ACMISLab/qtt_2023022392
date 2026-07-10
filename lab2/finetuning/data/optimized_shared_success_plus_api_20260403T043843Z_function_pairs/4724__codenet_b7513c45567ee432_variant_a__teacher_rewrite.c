/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4724
 * Dataset record id: teacher::codenet_b7513c45567ee432_variant_a::grounded_direct_v1
 * sample_id: codenet_b7513c45567ee432_variant_a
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
int partition_threshold_stride_reduce(int *number, int left, int right, int threshold, int stride, long *low_acc, long *high_acc) {
    int i, j;
    int cut;
    long low = 0;
    long high = 0;

    if (number == 0 || stride <= 0 || left < 0 || right < left) {
        if (low_acc != 0) {
            *low_acc = 0;
        }
        if (high_acc != 0) {
            *high_acc = 0;
        }
        return -1;
    }

    i = left;
    j = right;
    while (i <= j) {
        while (i <= right && number[i * stride] < threshold) {
            low += number[i * stride];
            i++;
        }
        while (j >= left && number[j * stride] > threshold) {
            high += number[j * stride];
            j--;
        }

        if (i <= j) {
            int left_val = number[i * stride];
            int right_val = number[j * stride];

            number[i * stride] = right_val;
            number[j * stride] = left_val;

            if (number[i * stride] <= threshold) {
                low += number[i * stride];
            } else {
                high += number[i * stride];
            }

            if (i != j) {
                if (number[j * stride] <= threshold) {
                    low += number[j * stride];
                } else {
                    high += number[j * stride];
                }
            }

            i++;
            j--;
        }
    }

    cut = i;
    while (i <= right) {
        int v = number[i * stride];
        if (v <= threshold) {
            low += v;
        } else {
            high += v;
        }
        i++;
    }
    while (j >= left) {
        int v = number[j * stride];
        if (v <= threshold) {
            low += v;
        } else {
            high += v;
        }
        j--;
    }

    if (low_acc != 0) {
        *low_acc = low;
    }
    if (high_acc != 0) {
        *high_acc = high;
    }

    return cut;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_threshold_stride_reduce(int *number, int left, int right, int threshold, int stride, long *low_acc, long *high_acc)
{
    int i, j;
    int cut;
    long low = 0;
    long high = 0;

    if (number == 0 || stride <= 0 || left < 0 || right < left) {
        if (low_acc != 0) {
            *low_acc = 0;
        }
        if (high_acc != 0) {
            *high_acc = 0;
        }
        return -1;
    }

    i = left;
    j = right;

    const ptrdiff_t stride_pd = (ptrdiff_t)stride;
    const ptrdiff_t byte_stride = stride_pd * (ptrdiff_t)sizeof(int);

    while (i <= j) {
        while (i <= right && number[(ptrdiff_t)i * stride_pd] < threshold) {
            low += (long)number[(ptrdiff_t)i * stride_pd];
            i++;
        }
        while (j >= left && number[(ptrdiff_t)j * stride_pd] > threshold) {
            high += (long)number[(ptrdiff_t)j * stride_pd];
            j--;
        }

        if (i <= j) {
            int left_val = number[(ptrdiff_t)i * stride_pd];
            int right_val = number[(ptrdiff_t)j * stride_pd];

            number[(ptrdiff_t)i * stride_pd] = right_val;
            number[(ptrdiff_t)j * stride_pd] = left_val;

            if (number[(ptrdiff_t)i * stride_pd] <= threshold) {
                low += (long)number[(ptrdiff_t)i * stride_pd];
            } else {
                high += (long)number[(ptrdiff_t)i * stride_pd];
            }

            if (i != j) {
                if (number[(ptrdiff_t)j * stride_pd] <= threshold) {
                    low += (long)number[(ptrdiff_t)j * stride_pd];
                } else {
                    high += (long)number[(ptrdiff_t)j * stride_pd];
                }
            }

            i++;
            j--;
        }
    }

    cut = i;

    if (i <= right) {
        size_t vlmax = __riscv_vsetvl_e32m2((size_t)-1);
        vint32m2_t acc_total = __riscv_vmv_v_x_i32m2(0, vlmax);
        vint32m2_t acc_low = __riscv_vmv_v_x_i32m2(0, vlmax);

        while (i <= right) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)(right - i + 1));
            vint32m2_t v = __riscv_vlse32_v_i32m2(number + (ptrdiff_t)i * stride_pd, byte_stride, vl);
            vbool16_t m_low = __riscv_vmsle_vx_i32m2_b16(v, threshold, vl);
            vint32m2_t v_low = __riscv_vmerge_vxm_i32m2(v, 0, m_low, vl);
            acc_total = __riscv_vadd_vv_i32m2(acc_total, v, vl);
            acc_low = __riscv_vadd_vv_i32m2(acc_low, v_low, vl);
            i += (int)vl;
        }

        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t sum_total_v = __riscv_vredsum_vs_i32m2_i32m1(acc_total, z, vlmax);
        vint32m1_t sum_low_v = __riscv_vredsum_vs_i32m2_i32m1(acc_low, z, vlmax);
        int sum_total = __riscv_vmv_x_s_i32m1_i32(sum_total_v);
        int sum_low = __riscv_vmv_x_s_i32m1_i32(sum_low_v);

        low += (long)sum_low;
        high += (long)(sum_total - sum_low);
    }

    if (j >= left) {
        size_t vlmax = __riscv_vsetvl_e32m2((size_t)-1);
        vint32m2_t acc_total = __riscv_vmv_v_x_i32m2(0, vlmax);
        vint32m2_t acc_low = __riscv_vmv_v_x_i32m2(0, vlmax);

        while (j >= left) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)(j - left + 1));
            vint32m2_t v = __riscv_vlse32_v_i32m2(number + (ptrdiff_t)j * stride_pd, -byte_stride, vl);
            vbool16_t m_low = __riscv_vmsle_vx_i32m2_b16(v, threshold, vl);
            vint32m2_t v_low = __riscv_vmerge_vxm_i32m2(v, 0, m_low, vl);
            acc_total = __riscv_vadd_vv_i32m2(acc_total, v, vl);
            acc_low = __riscv_vadd_vv_i32m2(acc_low, v_low, vl);
            j -= (int)vl;
        }

        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t sum_total_v = __riscv_vredsum_vs_i32m2_i32m1(acc_total, z, vlmax);
        vint32m1_t sum_low_v = __riscv_vredsum_vs_i32m2_i32m1(acc_low, z, vlmax);
        int sum_total = __riscv_vmv_x_s_i32m1_i32(sum_total_v);
        int sum_low = __riscv_vmv_x_s_i32m1_i32(sum_low_v);

        low += (long)sum_low;
        high += (long)(sum_total - sum_low);
    }

    if (low_acc != 0) {
        *low_acc = low;
    }
    if (high_acc != 0) {
        *high_acc = high;
    }

    return cut;
}

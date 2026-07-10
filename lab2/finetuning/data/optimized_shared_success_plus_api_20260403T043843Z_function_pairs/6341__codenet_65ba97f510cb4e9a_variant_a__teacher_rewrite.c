/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6341
 * Dataset record id: teacher::codenet_65ba97f510cb4e9a_variant_a::skeleton_first_v1
 * sample_id: codenet_65ba97f510cb4e9a_variant_a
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
int stride_gate_filter_reduce(const int *data, int n, int stride, int gate, int suppress_steps, int *mask, long long *kept_sum) {
    if (data == 0 || mask == 0 || kept_sum == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (suppress_steps < 0) {
        suppress_steps = 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    int trigger_count = 0;
    for (int i = 0; i < n; i += stride) {
        if (!mask[i]) {
            continue;
        }

        int pivot = data[i];
        if (pivot >= gate) {
            ++trigger_count;
            int stop = i + suppress_steps * stride;
            for (int j = i + stride; j < n && j <= stop; j += stride) {
                if (data[j] <= pivot) {
                    mask[j] = 0;
                } else {
                    break;
                }
            }
        } else if (pivot < 0) {
            mask[i] = 0;
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        if (mask[i]) {
            sum += data[i];
        }
    }

    *kept_sum = sum;
    return trigger_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gate_filter_reduce(const int *data, int n, int stride, int gate, int suppress_steps, int *mask, long long *kept_sum)
{
    if (data == 0 || mask == 0 || kept_sum == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (suppress_steps < 0) {
        suppress_steps = 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(mask + i), ones, vl);
        i += (int)vl;
    }

    int trigger_count = 0;
    for (int i = 0; i < n; i += stride) {
        if (!mask[i]) {
            continue;
        }

        int pivot = data[i];
        if (pivot >= gate) {
            ++trigger_count;
            int stop = i + suppress_steps * stride;
            for (int j = i + stride; j < n && j <= stop; j += stride) {
                if (data[j] <= pivot) {
                    mask[j] = 0;
                } else {
                    break;
                }
            }
        } else if (pivot < 0) {
            mask[i] = 0;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vdata = __riscv_vle32_v_i32m1((const int32_t *)(data + i), vl);
        vint32m1_t vmask = __riscv_vle32_v_i32m1((const int32_t *)(mask + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vmask, 0, vl);

        vint64m2_t vdata64 = __riscv_vwcvt_x_x_v_i64m2(vdata, vl);
        vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t vsel = __riscv_vmerge_vvm_i64m2(vzero64, vdata64, m, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vsel, vl);
        i += (int)vl;
    }

    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    *kept_sum = sum;
    return trigger_count;
}

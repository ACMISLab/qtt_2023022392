/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2715
 * Dataset record id: teacher::codenet_645d7f024ca937bb_variant_a::grounded_direct_v1
 * sample_id: codenet_645d7f024ca937bb_variant_a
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
long long prune_stride_neighbors(int *arr, int n, int stride, int near_gap, unsigned char *valid) {
    if (arr == 0 || valid == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (near_gap < 0) {
        near_gap = -near_gap;
    }

    for (int i = 0; i < n; ++i) {
        valid[i] = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (!valid[i]) {
            continue;
        }

        int pivot = *(arr + i);
        long long pivot_abs = pivot < 0 ? -(long long)pivot : (long long)pivot;

        for (int j = i + stride; j < n; j += stride) {
            if (!valid[j]) {
                continue;
            }

            int value = *(arr + j);
            long long value_abs = value < 0 ? -(long long)value : (long long)value;

            if (value_abs >= pivot_abs && value_abs - pivot_abs <= (long long)near_gap) {
                valid[j] = 0;
            } else if (value_abs > pivot_abs + (long long)near_gap) {
                *(arr + j) = value > 0 ? value - near_gap : value + near_gap;
            }
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        if (valid[i]) {
            sum += *(arr + i);
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long prune_stride_neighbors(int *arr, int n, int stride, int near_gap, unsigned char *valid)
{
    if (arr == 0 || valid == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (near_gap < 0) {
        near_gap = -near_gap;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t ones = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(valid + i), ones, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        if (!valid[i]) {
            continue;
        }

        int pivot = *(arr + i);
        long long pivot_abs = pivot < 0 ? -(long long)pivot : (long long)pivot;
        long long pivot_plus = pivot_abs + (long long)near_gap;

        for (int j = i + stride; j < n; j += stride) {
            if (!valid[j]) {
                continue;
            }

            int value = *(arr + j);
            long long value_abs = value < 0 ? -(long long)value : (long long)value;

            if (value_abs >= pivot_abs && value_abs <= pivot_plus) {
                valid[j] = 0;
            } else if (value_abs > pivot_plus) {
                *(arr + j) = value > 0 ? value - near_gap : value + near_gap;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint8mf4_t vvalid = __riscv_vle8_v_u8mf4((const uint8_t *)(valid + i), vl);
        vbool32_t m_valid = __riscv_vmsne_vx_u8mf4_b32(vvalid, 0, vl);

        vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint64m2_t vvals64 = __riscv_vsext_vf2_i64m2(vvals, vl);

        vacc = __riscv_vadd_vv_i64m2_m(m_valid, vacc, vvals64, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vred);
}

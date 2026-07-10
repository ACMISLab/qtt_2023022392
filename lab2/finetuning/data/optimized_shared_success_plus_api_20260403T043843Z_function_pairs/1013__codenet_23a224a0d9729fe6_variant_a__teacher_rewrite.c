/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1013
 * Dataset record id: teacher::codenet_23a224a0d9729fe6_variant_a::grounded_direct_v1
 * sample_id: codenet_23a224a0d9729fe6_variant_a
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
int filtered_stride_reduction(const int *data, int n, int stride, int cutoff, unsigned char *keep) {
    if (data == 0 || keep == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        keep[i] = 1;
    }

    for (int base = 2; base * base < n; ++base) {
        if ((data[base] & 1) == 0) {
            continue;
        }

        for (int idx = base * 2; idx < n; idx += base) {
            int prev = data[idx - base];
            int diff = data[idx] - prev;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff > cutoff) {
                keep[idx] = 0;
            }
        }
    }

    int total = 0;
    for (int i = 0; i < n; i += stride) {
        if (keep[i]) {
            total += data[i];
        } else {
            total -= data[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filtered_stride_reduction(const int *data, int n, int stride, int cutoff, unsigned char *keep)
{
    if (data == 0 || keep == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        keep[i] = 1;
    }

    for (int base = 2; base * base < n; ++base) {
        if ((data[base] & 1) == 0) {
            continue;
        }

        for (int idx = base * 2; idx < n; idx += base) {
            int prev = data[idx - base];
            int diff = data[idx] - prev;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff > cutoff) {
                keep[idx] = 0;
            }
        }
    }

    int total = 0;
    int count = (n + stride - 1) / stride;
    const int *data_ptr = data;
    const unsigned char *keep_ptr = keep;
    ptrdiff_t data_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t keep_byte_stride = (ptrdiff_t)stride;

    size_t vlmax = __riscv_vsetvl_e32m8((size_t)count);
    vint32m8_t vacc = __riscv_vmv_v_x_i32m8(0, vlmax);

    for (int i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(count - i));

        vint32m8_t vdata = __riscv_vlse32_v_i32m8(data_ptr, data_byte_stride, vl);
        vuint8m2_t vkeep = __riscv_vlse8_v_u8m2(keep_ptr, keep_byte_stride, vl);
        vbool4_t mkeep = __riscv_vmsne_vx_u8m2_b4(vkeep, 0, vl);

        vint32m8_t vneg = __riscv_vneg_v_i32m8(vdata, vl);
        vint32m8_t vsigned = __riscv_vmerge_vvm_i32m8(vneg, vdata, mkeep, vl);
        vacc = __riscv_vadd_vv_i32m8(vacc, vsigned, vl);

        data_ptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
        keep_ptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
        i += (int)vl;
    }

    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m8_i32m1(vacc, vzero, vlmax);
    int32_t sum_val;
    __riscv_vse32_v_i32m1(&sum_val, vred, vl1);
    total = (int)sum_val;

    return total;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4595
 * Dataset record id: teacher::codenet_b200d30d9dc584a0_variant_a::grounded_direct_v1
 * sample_id: codenet_b200d30d9dc584a0_variant_a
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
long long selective_stride_reduce(const int *input, int n, int stride, unsigned char *mask) {
    if (input == 0 || mask == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (!mask[i]) {
            continue;
        }

        int step = i + 2;
        int pivot = input[i];

        for (int j = i + step; j < n; j += step) {
            int v = input[j];
            if (v >= pivot) {
                mask[j] = 0;
            } else if (((j - i) / step) % 3 == 1) {
                mask[j] = 1;
            }
        }
    }

    long long acc = 0;
    for (int k = 0; k < n; k += stride) {
        if (mask[k]) {
            acc += (long long)input[k] * (k + 1);
        } else {
            acc -= input[k];
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long selective_stride_reduce(const int *input, int n, int stride, unsigned char *mask)
{
    if (input == 0 || mask == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t v1 = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
        __riscv_vse8_v_u8m8(mask + i, v1, vl);
        i += (int)vl;
    }

    for (int ii = 0; ii < n; ++ii) {
        if (!mask[ii]) {
            continue;
        }

        int step = ii + 2;
        int pivot = input[ii];

        for (int j = ii + step; j < n; j += step) {
            int v = input[j];
            if (v >= pivot) {
                mask[j] = 0;
            } else if (((j - ii) / step) % 3 == 1) {
                mask[j] = 1;
            }
        }
    }

    long long acc = 0;
    int k = 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    if (vlmax > 0) {
        const long long last_off = (long long)stride * (long long)(vlmax - 1);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        while ((long long)k + last_off < (long long)n) {
            const ptrdiff_t in_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
            const ptrdiff_t m_stride = (ptrdiff_t)stride;

            vint32m1_t vin = __riscv_vlse32_v_i32m1(input + k, in_stride, vlmax);
            vuint8mf4_t vm = __riscv_vlse8_v_u8mf4(mask + k, m_stride, vlmax);
            vbool32_t m = __riscv_vmsne_vx_u8mf4_b32(vm, 0, vlmax);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            vuint32m1_t offs = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vlmax);
            vuint32m1_t idxu = __riscv_vadd_vx_u32m1(offs, (uint32_t)(k + 1), vlmax);
            vint32m1_t idx = __riscv_vreinterpret_v_u32m1_i32m1(idxu);

            vint64m2_t prod = __riscv_vwmul_vv_i64m2(vin, idx, vlmax);
            vint64m2_t in64 = __riscv_vsext_vf2_i64m2(vin, vlmax);
            vint64m2_t neg = __riscv_vneg_v_i64m2(in64, vlmax);

            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, prod, vlmax);
            vacc = __riscv_vadd_vv_i64m2_m(__riscv_vmnot_m_b32(m, vlmax), vacc, neg, vlmax);

            k += stride * (int)vlmax;
        }

        int64_t tmp[vlmax];
        __riscv_vse64_v_i64m2(tmp, vacc, vlmax);
        for (size_t i = 0; i < vlmax; ++i) {
            acc += (long long)tmp[i];
        }
    }

    for (; k < n; k += stride) {
        if (mask[k]) {
            acc += (long long)input[k] * (long long)(k + 1);
        } else {
            acc -= (long long)input[k];
        }
    }

    return acc;
}

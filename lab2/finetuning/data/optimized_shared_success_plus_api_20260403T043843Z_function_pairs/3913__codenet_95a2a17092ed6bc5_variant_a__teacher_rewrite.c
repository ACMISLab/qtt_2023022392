/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3913
 * Dataset record id: teacher::codenet_95a2a17092ed6bc5_variant_a::grounded_direct_v1
 * sample_id: codenet_95a2a17092ed6bc5_variant_a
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
int count_stride_nondivisible(const int *data, int n, int stride, unsigned char *keep) {
    if (data == 0 || keep == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        keep[i] = 1;
    }

    for (int base = 0; base < stride && base < n; ++base) {
        for (int i = base; i < n; i += stride) {
            if (!keep[i]) {
                continue;
            }

            long long pivot = (long long)data[i];
            if (pivot < 0) {
                pivot = -pivot;
            }

            if (pivot == 0) {
                keep[i] = 0;
                continue;
            }
            if (pivot == 1) {
                continue;
            }

            for (int j = i + stride; j < n; j += stride) {
                if (!keep[j]) {
                    continue;
                }

                long long x = (long long)data[j];
                if (x < 0) {
                    x = -x;
                }

                if (x != 0 && (x % pivot) == 0) {
                    keep[j] = 0;
                }
            }
        }
    }

    int ret = 0;
    for (int i = 0; i < n; ++i) {
        if (keep[i]) {
            ++ret;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_nondivisible(const int *data, int n, int stride, unsigned char *keep)
{
    if (data == 0 || keep == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        keep[i] = 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t keep_byte_stride = (ptrdiff_t)stride;

    for (int base = 0; base < stride && base < n; ++base) {
        for (int i = base; i < n; i += stride) {
            if (!keep[i]) {
                continue;
            }

            long long pivot = (long long)data[i];
            if (pivot < 0) {
                pivot = -pivot;
            }

            if (pivot == 0) {
                keep[i] = 0;
                continue;
            }
            if (pivot == 1) {
                continue;
            }

            int pivot_i32 = (int)pivot;

            for (int j = i + stride; j < n; ) {
                int remain = ((n - 1 - j) / stride) + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remain);

                vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(data + j), byte_stride, vl);

                vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero32, vx, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vx, vneg, m_neg, vl);

                vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vabs, 0, vl);
                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vabs, pivot_i32, vl);
                vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);

                vuint8mf4_t vkeep = __riscv_vlse8_v_u8mf4((const uint8_t *)(keep + j), keep_byte_stride, vl);
                vbool32_t m_keep = __riscv_vmsne_vx_u8mf4_b32(vkeep, 0, vl);

                vbool32_t m_clear = __riscv_vmand_mm_b32(m_keep, m_nz, vl);
                m_clear = __riscv_vmand_mm_b32(m_clear, m_div0, vl);

                vuint8mf4_t vnew = __riscv_vmerge_vxm_u8mf4(vkeep, 0, m_clear, vl);
                __riscv_vsse8_v_u8mf4((uint8_t *)(keep + j), keep_byte_stride, vnew, vl);

                j += (int)vl * stride;
            }
        }
    }

    int ret = 0;
    for (int i = 0; i < n; ++i) {
        if (keep[i]) {
            ++ret;
        }
    }
    return ret;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6796
 * Dataset record id: teacher::codenet_4edff9c649923d02_variant_a::grounded_direct_v1
 * sample_id: codenet_4edff9c649923d02_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int gcd_reduce_strided_if(const int *values, int length, int stride, int threshold, int *gcd_history) {
    if (values == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    const int *p = values;
    int current = 0;
    int kept = 0;
    int idx = 0;

    while (idx < length) {
        long long raw = *p;
        if (raw < 0) {
            raw = -raw;
        }

        int v = (raw > 2147483647LL) ? 2147483647 : (int)raw;
        if (v >= threshold && v != 0) {
            if (current == 0) {
                current = v;
            } else {
                int a = current;
                int b = v;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                current = a;
            }

            if (gcd_history != 0) {
                gcd_history[kept] = current;
            }
            kept++;

            if (current == 1) {
                break;
            }
        }

        p += stride;
        idx++;
    }

    return current;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_reduce_strided_if(const int *values, int length, int stride, int threshold, int *gcd_history)
{
    if (values == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int current = 0;
    int kept = 0;
    int idx = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (idx < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - idx));
        const int32_t *base = (const int32_t *)(values + (ptrdiff_t)idx * (ptrdiff_t)stride);
        vint32m1_t vs32 = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vs32, vl);

        vint64m2_t sign = __riscv_vsra_vx_i64m2(v64, 63, vl);
        vint64m2_t xored = __riscv_vxor_vv_i64m2(v64, sign, vl);
        vint64m2_t vabs = __riscv_vsub_vv_i64m2(xored, sign, vl);
        vint64m2_t vclamp = __riscv_vmin_vx_i64m2(vabs, 2147483647LL, vl);

        vbool32_t m_ge = __riscv_vmsge_vx_i64m2_b32(vclamp, (int64_t)threshold, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i64m2_b32(vclamp, 0, vl);
        vbool32_t m_keep = __riscv_vmand_mm_b32(m_ge, m_nz, vl);

        if (__riscv_vcpop_m_b32(m_keep, vl) != 0) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            while (1) {
                long first = __riscv_vfirst_m_b32(m_keep, vl);
                if (first < 0) break;

                vint64m2_t shifted = __riscv_vslidedown_vx_i64m2(vclamp, (size_t)first, vl);
                long long val64 = __riscv_vmv_x_s_i64m2_i64(shifted);
                int v = (int)val64;

                if (current == 0) {
                    current = v;
                } else {
                    int a = current;
                    int b = v;
                    while (b != 0) {
                        int r = a % b;
                        a = b;
                        b = r;
                    }
                    current = a;
                }

                if (gcd_history != 0) {
                    gcd_history[kept] = current;
                }
                kept++;

                if (current == 1) {
                    return current;
                }

                vbool32_t m_ne = __riscv_vmsne_vx_u32m1_b32(vid, (uint32_t)first, vl);
                m_keep = __riscv_vmand_mm_b32(m_keep, m_ne, vl);
            }
        }

        idx += (int)vl;
    }

    return current;
}

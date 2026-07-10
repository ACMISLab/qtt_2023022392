/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5982
 * Dataset record id: teacher::codenet_1395f239614cd51a_variant_a::whitelist_strict_v1
 * sample_id: codenet_1395f239614cd51a_variant_a
 * split: train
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
int reduce_stride_gcd(const int *data, int n, int stride, int threshold, long long *gcd_out) {
    int i = 0;
    int count = 0;
    int has_value = 0;
    long long g = 0;

    if (!data || !gcd_out || n <= 0 || stride <= 0) {
        return 0;
    }

    while (i < n) {
        long long v = data[i];
        if (v < 0) {
            v = -v;
        }

        if (v >= (long long)threshold && v != 0) {
            if (!has_value) {
                g = v;
                has_value = 1;
            } else {
                long long a = g;
                long long b = v;
                while (b > 0) {
                    long long r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
            count++;
        }

        i += stride;
    }

    *gcd_out = has_value ? g : 0;
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_gcd(const int *data, int n, int stride, int threshold, long long *gcd_out)
{
    if (!data || !gcd_out || n <= 0 || stride <= 0) {
        return 0;
    }

    long long g = 0;
    int has_value = 0;

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t total = (size_t)((n + stride - 1) / stride);
    size_t vlmax = __riscv_vsetvl_e32m1(total);
    vuint32m1_t count_acc = __riscv_vmv_v_x_u32m1(0u, vlmax);

    int i = 0;
    while (i < n) {
        long long remaining = (long long)n - (long long)i;
        long long safe = (remaining + (long long)stride - 1LL) / (long long)stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)safe);

        vint32m1_t v32 = __riscv_vlse32_v_i32m1((const int32_t *)(data + i), byte_stride, vl);
        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i64m2_b32(v64, 0, vl);
        vint64m2_t vneg = __riscv_vneg_v_i64m2(v64, vl);
        vint64m2_t vabs = __riscv_vmerge_vvm_i64m2(v64, vneg, m_neg, vl);

        vbool32_t m_ge = __riscv_vmsge_vx_i64m2_b32(vabs, (int64_t)threshold, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i64m2_b32(vabs, 0, vl);
        vbool32_t m = __riscv_vmand_mm_b32(m_ge, m_nz, vl);

        vuint32m1_t zeros = __riscv_vmv_v_x_u32m1(0u, vl);
        vuint32m1_t hits = __riscv_vmerge_vxm_u32m1(zeros, 1u, m, vl);
        count_acc = __riscv_vadd_vv_u32m1(count_acc, hits, vl);

        vbool32_t m_left = m;
        for (;;) {
            long lane = __riscv_vfirst_m_b32(m_left, vl);
            if (lane < 0) {
                break;
            }

            vint64m2_t vsl = __riscv_vslidedown_vx_i64m2(vabs, (size_t)lane, vl);
            long long val = (long long)__riscv_vmv_x_s_i64m2_i64(vsl);

            if (!has_value) {
                g = val;
                has_value = 1;
            } else {
                long long a = g;
                long long b = val;
                while (b > 0) {
                    long long r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }

            vbool32_t first = __riscv_vmsof_m_b32(m_left, vl);
            m_left = __riscv_vmxor_mm_b32(m_left, first, vl);
        }

        i += stride * (int)vl;
    }

    vuint32m1_t zero = __riscv_vmv_v_x_u32m1(0u, 1);
    vuint32m1_t count_v = __riscv_vredsum_vs_u32m1_u32m1(count_acc, zero, vlmax);
    int count = (int)__riscv_vmv_x_s_u32m1_u32(count_v);

    *gcd_out = has_value ? g : 0;
    return count;
}

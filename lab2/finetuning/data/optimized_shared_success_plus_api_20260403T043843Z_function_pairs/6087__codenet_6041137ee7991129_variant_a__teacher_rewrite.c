/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6087
 * Dataset record id: teacher::codenet_6041137ee7991129_variant_a::whitelist_strict_v1
 * sample_id: codenet_6041137ee7991129_variant_a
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
long long reduce_strided_composites(const int *data, int n, int stride, int *tags) {
    long long acc = 0;
    if (!data || !tags || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        const int *p = data + i * stride;
        int x = *p;
        int composite = 0;
        int smallest_factor = 0;

        if (x > 3) {
            for (int d = 2; d <= x / d; ++d) {
                if (x % d == 0) {
                    composite = 1;
                    smallest_factor = d;
                    break;
                }
            }
        }

        tags[i] = composite;
        if (composite) {
            acc += (long long)(x - smallest_factor);
        } else if (x > 1) {
            acc -= x;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_composites(const int *data, int n, int stride, int *tags)
{
    if (!data || !tags || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e64m2();
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int *base = data + (ptrdiff_t)i * stride;

        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t m_active = __riscv_vmsgt_vx_i32m1_b32(vx, 3, vl);
        vbool32_t m_found = __riscv_vmsne_vv_i32m1_b32(vx, vx, vl);
        vint32m1_t vsfactor = __riscv_vmv_v_x_i32m1(0, vl);

        for (int d = 2;; ++d) {
            vint32m1_t vquot = __riscv_vdiv_vx_i32m1(vx, d, vl);
            vbool32_t m_cont = __riscv_vmsge_vx_i32m1_b32(vquot, d, vl);

            vbool32_t m_pending = __riscv_vmand_mm_b32(m_active, m_cont, vl);
            m_pending = __riscv_vmand_mm_b32(m_pending, __riscv_vmnot_m_b32(m_found, vl), vl);

            if (__riscv_vcpop_m_b32(m_pending, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
            vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_update = __riscv_vmand_mm_b32(m_pending, m_div0, vl);

            vsfactor = __riscv_vmerge_vxm_i32m1(vsfactor, d, m_update, vl);
            m_found = __riscv_vmor_mm_b32(m_found, m_update, vl);
        }

        vint32m1_t vtags = __riscv_vmv_v_x_i32m1(0, vl);
        vtags = __riscv_vmerge_vxm_i32m1(vtags, 1, m_found, vl);
        __riscv_vse32_v_i32m1(tags + i, vtags, vl);

        (void)__riscv_vsetvl_e64m2(vl);
        vint64m2_t vx64 = __riscv_vwadd_vx_i64m2(vx, 0, vl);
        vint64m2_t vsf64 = __riscv_vwadd_vx_i64m2(vsfactor, 0, vl);
        vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);

        vint64m2_t vcontrib = vzero;
        vint64m2_t vcomp = __riscv_vsub_vv_i64m2(vx64, vsf64, vl);
        vcontrib = __riscv_vmerge_vvm_i64m2(vcontrib, vcomp, m_found, vl);

        vbool32_t m_xgt1 = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);
        vbool32_t m_sub = __riscv_vmand_mm_b32(m_xgt1, __riscv_vmnot_m_b32(m_found, vl), vl);
        vint64m2_t vnegx = __riscv_vsub_vv_i64m2(vzero, vx64, vl);
        vcontrib = __riscv_vmerge_vvm_i64m2(vcontrib, vnegx, m_sub, vl);

        vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, vcontrib, vl);

        i += (int)vl;
    }

    __riscv_vsetvlmax_e64m2();
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t sum_lane[1];
    __riscv_vse64_v_i64m1(sum_lane, vsum, 1);
    return (long long)sum_lane[0];
}

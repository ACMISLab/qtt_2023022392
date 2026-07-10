/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4158
 * Dataset record id: teacher::codenet_9fdedd17f356f88e_variant_a::grounded_direct_v1
 * sample_id: codenet_9fdedd17f356f88e_variant_a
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
int mark_composites_with_stride(const int *values, int n, int stride, int *mask) {
    if (values == 0 || mask == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 0;
    }

    int reduction = 0;

    for (int start = 0; start < stride && start < n; ++start) {
        for (int idx = start; idx < n; idx += stride) {
            int v = values[idx];
            int composite = 0;

            if (v < 2) {
                composite = 1;
            } else {
                for (int d = 2; d <= v / d; ++d) {
                    if (v % d == 0) {
                        composite = 1;
                        break;
                    }
                }
            }

            if (composite) {
                mask[idx] = 1;
                reduction += v;
            } else {
                reduction -= v;
            }
        }
    }

    for (int idx = stride; idx < n; idx += stride) {
        if (mask[idx - stride] != 0 && values[idx] > values[idx - stride]) {
            mask[idx] = 1;
        }
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_composites_with_stride(const int *values, int n, int stride, int *mask)
{
    if (values == 0 || mask == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(mask + i, vzero, vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const int vlmax_i = (int)vlmax;
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    int scalar_sum = 0;

    for (int start = 0; start < stride && start < n; ++start) {
        int count = (n - start + stride - 1) / stride;
        int i = 0;

        for (; i + vlmax_i <= count; i += vlmax_i) {
            const int *vbase = values + start + i * stride;
            int *mbase = mask + start + i * stride;

            vint32m1_t vv = __riscv_vlse32_v_i32m1(vbase, byte_stride, vlmax);

            vbool32_t m_lt2 = __riscv_vmslt_vx_i32m1_b32(vv, 2, vlmax);
            vint32m1_t vpar = __riscv_vand_vx_i32m1(vv, 1, vlmax);
            vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vpar, 0, vlmax);
            vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(vv, 2, vlmax);
            vbool32_t m_even_comp = __riscv_vmand_mm_b32(m_even, m_gt2, vlmax);
            vbool32_t m_comp = __riscv_vmor_mm_b32(m_lt2, m_even_comp, vlmax);

            vbool32_t m_odd = __riscv_vmnot_m_b32(m_even, vlmax);
            vbool32_t m_cont = __riscv_vmand_mm_b32(m_odd, m_gt2, vlmax);
            for (int d = 3; __riscv_vcpop_m_b32(m_cont, vlmax) != 0; d += 2) {
                long long d2_ll = (long long)d * (long long)d;
                if (d2_ll > 2147483647LL) {
                    break;
                }
                vbool32_t m_d2_le_v = __riscv_vmsge_vx_i32m1_b32(vv, (int)d2_ll, vlmax);
                vbool32_t m_check = __riscv_vmand_mm_b32(m_cont, m_d2_le_v, vlmax);
                if (__riscv_vcpop_m_b32(m_check, vlmax) == 0) {
                    break;
                }

                vint32m1_t rem = __riscv_vrem_vx_i32m1(vv, d, vlmax);
                vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vlmax);
                vbool32_t m_hit = __riscv_vmand_mm_b32(m_check, m_div0, vlmax);
                m_comp = __riscv_vmor_mm_b32(m_comp, m_hit, vlmax);

                vbool32_t m_not_hit = __riscv_vmnot_m_b32(m_hit, vlmax);
                m_cont = __riscv_vmand_mm_b32(m_cont, m_d2_le_v, vlmax);
                m_cont = __riscv_vmand_mm_b32(m_cont, m_not_hit, vlmax);
            }

            vint32m1_t vm = __riscv_vmerge_vxm_i32m1(vzero, 1, m_comp, vlmax);
            __riscv_vsse32_v_i32m1(mbase, byte_stride, vm, vlmax);

            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vv, vlmax);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vneg, vv, m_comp, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vlmax);
        }

        for (; i < count; ++i) {
            int idx = start + i * stride;
            int v = values[idx];
            int composite = 0;
            if (v < 2) {
                composite = 1;
            } else {
                for (int d = 2; d <= v / d; ++d) {
                    if (v % d == 0) {
                        composite = 1;
                        break;
                    }
                }
            }

            mask[idx] = composite;
            if (composite) {
                scalar_sum += v;
            } else {
                scalar_sum -= v;
            }
        }
    }

    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero1, vlmax);
    int reduction = (int)__riscv_vmv_x_s_i32m1_i32(vred) + scalar_sum;

    for (int idx = stride; idx < n; idx += stride) {
        if (mask[idx - stride] != 0 && values[idx] > values[idx - stride]) {
            mask[idx] = 1;
        }
    }

    return reduction;
}

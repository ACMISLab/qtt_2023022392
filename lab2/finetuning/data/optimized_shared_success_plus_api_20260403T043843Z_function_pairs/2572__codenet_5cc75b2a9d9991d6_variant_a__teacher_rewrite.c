/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2572
 * Dataset record id: teacher::codenet_5cc75b2a9d9991d6_variant_a::grounded_direct_v1
 * sample_id: codenet_5cc75b2a9d9991d6_variant_a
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
int count_strided_triplet_bins(const int *x, int n, int target, int stride, int *bins, int bin_count) {
    if (!x || !bins || n <= 0 || bin_count <= 0 || stride <= 0) return 0;

    for (int b = 0; b < bin_count; ++b) {
        bins[b] = 0;
    }

    int hit_count = 0;
    for (int i = 0; i < n; i += stride) {
        const int *pi = x + i;
        for (int j = i + stride; j < n; j += stride) {
            const int *pj = x + j;
            int partial = *pi + *pj;
            for (int k = j + stride; k < n; k += stride) {
                int residual = target - partial - x[k];
                if (residual >= 0 && residual < bin_count) {
                    bins[residual] += 1;
                    hit_count += 1;
                } else if (residual < 0 && residual >= -bin_count) {
                    bins[bin_count + residual] -= 1;
                }
            }
        }
    }

    int positive_mass = 0;
    for (int b = 0; b < bin_count; ++b) {
        if (bins[b] > 0) positive_mass += bins[b];
    }

    return hit_count + positive_mass;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_triplet_bins(const int *x, int n, int target, int stride, int *bins, int bin_count)
{
    if (!x || !bins || n <= 0 || bin_count <= 0 || stride <= 0) return 0;

    for (int b = 0; b < bin_count; ++b) {
        bins[b] = 0;
    }

    int hit_count = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; i += stride) {
        const int xi = x[i];
        for (int j = i + stride; j < n; j += stride) {
            int partial = xi + x[j];

            for (int k = j + stride; k < n; ) {
                int remain = ((n - 1 - k) / stride) + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remain);

                vint32m1_t vxk = __riscv_vlse32_v_i32m1(x + k, byte_stride, vl);
                vint32m1_t vtmp = __riscv_vadd_vx_i32m1(vxk, partial, vl);
                vint32m1_t vres = __riscv_vrsub_vx_i32m1(vtmp, target, vl);

                vbool32_t m_pos = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(vres, 0, vl),
                                                      __riscv_vmslt_vx_i32m1_b32(vres, bin_count, vl),
                                                      vl);
                vbool32_t m_neg = __riscv_vmand_mm_b32(__riscv_vmslt_vx_i32m1_b32(vres, 0, vl),
                                                      __riscv_vmsge_vx_i32m1_b32(vres, -bin_count, vl),
                                                      vl);
                hit_count += (int)__riscv_vcpop_m_b32(m_pos, vl);

                const vint32m1_t v_idx_neg = __riscv_vadd_vx_i32m1(vres, bin_count, vl);
                const vint32m1_t v_idx = __riscv_vmerge_vvm_i32m1(v_idx_neg, vres, m_pos, vl);

                vbool32_t pending = __riscv_vmor_mm_b32(m_pos, m_neg, vl);
                while (1) {
                    long first = __riscv_vfirst_m_b32(pending, vl);
                    if (first < 0) break;

                    int idx0 = __riscv_vmv_x_s_i32m1_i32(
                        __riscv_vslidedown_vx_i32m1(v_idx, (size_t)first, vl));

                    vbool32_t m_same = __riscv_vmseq_vx_i32m1_b32(v_idx, idx0, vl);
                    m_same = __riscv_vmand_mm_b32(m_same, pending, vl);

                    size_t cnt_plus = __riscv_vcpop_m_b32(__riscv_vmand_mm_b32(m_same, m_pos, vl), vl);
                    size_t cnt_minus = __riscv_vcpop_m_b32(__riscv_vmand_mm_b32(m_same, m_neg, vl), vl);
                    bins[idx0] += (int)cnt_plus - (int)cnt_minus;

                    pending = __riscv_vmand_mm_b32(pending, __riscv_vmnot_m_b32(m_same, vl), vl);
                }

                k += (int)vl * stride;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)bin_count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int b = 0; b < bin_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bin_count - b));
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(bins + b), vl);
        vbool32_t m_gt0 = __riscv_vmsgt_vx_i32m1_b32(vb, 0, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vb, m_gt0, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vsel, vl);
        b += (int)vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int positive_mass;
    __riscv_vse32_v_i32m1((int32_t *)&positive_mass, red, 1);

    return hit_count + positive_mass;
}

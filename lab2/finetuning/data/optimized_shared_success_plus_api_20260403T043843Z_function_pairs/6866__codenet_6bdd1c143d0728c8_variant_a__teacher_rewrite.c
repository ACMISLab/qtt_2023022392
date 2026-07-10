/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6866
 * Dataset record id: teacher::codenet_6bdd1c143d0728c8_variant_a::grounded_direct_v1
 * sample_id: codenet_6bdd1c143d0728c8_variant_a
 * split: val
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
int accumulate_strided_quadruple_gaps(const int *values, int length, int stride, int target, long long *gap_sum)
{
    if (values == 0 || gap_sum == 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    long long total = 0;

    for (int i = 0; i < length; ++i) {
        int vi = values[i * stride];
        if (vi > target) {
            break;
        }

        for (int j = i; j < length; ++j) {
            int s2 = vi + values[j * stride];
            if (s2 > target) {
                break;
            }

            for (int k = j; k < length; ++k) {
                int s3 = s2 + values[k * stride];
                if (s3 > target) {
                    break;
                }

                for (int l = k; l < length; ++l) {
                    int sum = s3 + values[l * stride];
                    if (sum > target) {
                        break;
                    }

                    int gap = target - sum;
                    if ((gap & 1) == 0) {
                        total += (long long)gap * (l - i + 1);
                    } else {
                        total += (long long)gap;
                    }
                }
            }
        }
    }

    *gap_sum = total;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_quadruple_gaps(const int *values, int length, int stride, int target, long long *gap_sum)
{
    if (values == 0 || gap_sum == 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    long long total = 0;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < length; ++i) {
        int vi = values[i * stride];
        if (vi > target) {
            break;
        }

        for (int j = i; j < length; ++j) {
            int s2 = vi + values[j * stride];
            if (s2 > target) {
                break;
            }

            for (int k = j; k < length; ++k) {
                int s3 = s2 + values[k * stride];
                if (s3 > target) {
                    break;
                }

                size_t l = (size_t)k;
                vint64m2_t vacc = vzero64;

                while (l < (size_t)length) {
                    size_t remaining = (size_t)length - l;
                    vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

                    const int32_t *base = (const int32_t *)(values + l * (size_t)stride);
                    vint32m1_t vval = __riscv_vlse32_v_i32m1_m(active, base, byte_stride, vlmax);
                    vint32m1_t vsum = __riscv_vadd_vx_i32m1(vval, s3, vlmax);

                    vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vsum, target, vlmax);
                    vbool32_t m_gt_active = __riscv_vmand_mm_b32(m_gt, active, vlmax);
                    long first_gt = __riscv_vfirst_m_b32(m_gt_active, vlmax);

                    size_t prefix = (first_gt >= 0) ? (size_t)first_gt : remaining;
                    if (prefix == 0) {
                        break;
                    }

                    vbool32_t mprefix = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)prefix, vlmax);

                    vint32m1_t vgap = __riscv_vrsub_vx_i32m1(vsum, target, vlmax);
                    vint32m1_t vlsb = __riscv_vand_vx_i32m1(vgap, 1, vlmax);
                    vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vlmax);

                    int32_t base_span = (int32_t)((long long)l - (long long)i + 1LL);
                    vint32m1_t vido = __riscv_vreinterpret_v_u32m1_i32m1(vid);
                    vint32m1_t vspan = __riscv_vadd_vx_i32m1(vido, base_span, vlmax);

                    vint64m2_t contrib_odd = __riscv_vwadd_vx_i64m2(vgap, 0, vlmax);
                    vint64m2_t contrib_even = __riscv_vwmul_vv_i64m2(vgap, vspan, vlmax);

                    vbool32_t mevenp = __riscv_vmand_mm_b32(mprefix, meven, vlmax);
                    vbool32_t moddp = __riscv_vmand_mm_b32(mprefix, __riscv_vmnot_m_b32(meven, vlmax), vlmax);

                    contrib_even = __riscv_vmerge_vvm_i64m2(vzero64, contrib_even, mevenp, vlmax);
                    contrib_odd = __riscv_vmerge_vvm_i64m2(vzero64, contrib_odd, moddp, vlmax);

                    vacc = __riscv_vadd_vv_i64m2(vacc, contrib_even, vlmax);
                    vacc = __riscv_vadd_vv_i64m2(vacc, contrib_odd, vlmax);

                    l += prefix;
                    if (first_gt >= 0) {
                        break;
                    }
                }

                vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vinit, vlmax);
                int64_t part = 0;
                __riscv_vse64_v_i64m1(&part, red, 1);
                total += (long long)part;
            }
        }
    }

    *gap_sum = total;
    return 0;
}

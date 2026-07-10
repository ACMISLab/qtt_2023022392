/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5244
 * Dataset record id: teacher::codenet_cfa750f943692518_variant_a::grounded_direct_v1
 * sample_id: codenet_cfa750f943692518_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_fp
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
int partition_strided_reduce(float *a, int n, int stride, float pivot, float *sum_le, float *sum_gt)
{
    int lp = 0;
    int rp = n - 1;
    float left_acc = 0.0f;
    float right_acc = 0.0f;

    if (!a || !sum_le || !sum_gt || n <= 0 || stride <= 0) {
        if (sum_le) {
            *sum_le = 0.0f;
        }
        if (sum_gt) {
            *sum_gt = 0.0f;
        }
        return 0;
    }

    while (lp <= rp) {
        while (lp <= rp) {
            int li = lp * stride;
            float v = a[li];
            if (v <= pivot) {
                if (v < 0.0f) {
                    v = 0.0f;
                    a[li] = 0.0f;
                }
                left_acc += v;
                lp++;
            } else {
                break;
            }
        }

        while (lp <= rp) {
            int ri = rp * stride;
            float v = a[ri];
            if (v > pivot) {
                if (v > pivot * 2.0f) {
                    v = pivot * 2.0f;
                    a[ri] = v;
                }
                right_acc += v;
                rp--;
            } else {
                break;
            }
        }

        if (lp < rp) {
            int li = lp * stride;
            int ri = rp * stride;
            float t = a[li];
            a[li] = a[ri];
            a[ri] = t;
            lp++;
            rp--;
        }
    }

    *sum_le = left_acc;
    *sum_gt = right_acc;
    return lp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_strided_reduce(float *a, int n, int stride, float pivot, float *sum_le, float *sum_gt)
{
    int lp = 0;
    int rp = n - 1;

    if (!a || !sum_le || !sum_gt || n <= 0 || stride <= 0) {
        if (sum_le) {
            *sum_le = 0.0f;
        }
        if (sum_gt) {
            *sum_gt = 0.0f;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    ptrdiff_t neg_byte_stride = -byte_stride;
    float pivot2 = pivot * 2.0f;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vleft_sum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vright_sum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    while (lp <= rp) {
        while (lp <= rp) {
            int remaining = rp - lp + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vfloat32m1_t vx = __riscv_vlse32_v_f32m1(a + (ptrdiff_t)lp * stride, byte_stride, vl);
            vbool32_t m_le = __riscv_vmfle_vf_f32m1_b32(vx, pivot, vl);
            vbool32_t m_fail = __riscv_vmnot_m_b32(m_le, vl);
            vbool32_t m_prefix = __riscv_vmsbf_m_b32(m_fail, vl);

            int advanced = (int)__riscv_vcpop_m_b32(m_prefix, vl);
            if (advanced == 0) {
                break;
            }

            vfloat32m1_t vclamp = __riscv_vfmax_vf_f32m1(vx, 0.0f, vl);
            vleft_sum = __riscv_vfadd_vv_f32m1_m(m_prefix, vleft_sum, vclamp, vl);
            __riscv_vsse32_v_f32m1_m(m_prefix, a + (ptrdiff_t)lp * stride, byte_stride, vclamp, vl);

            lp += advanced;
            if (advanced < (int)vl) {
                break;
            }
        }

        while (lp <= rp) {
            int remaining = rp - lp + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vfloat32m1_t vx = __riscv_vlse32_v_f32m1(a + (ptrdiff_t)rp * stride, neg_byte_stride, vl);
            vbool32_t m_gt = __riscv_vmfgt_vf_f32m1_b32(vx, pivot, vl);
            vbool32_t m_fail = __riscv_vmnot_m_b32(m_gt, vl);
            vbool32_t m_prefix = __riscv_vmsbf_m_b32(m_fail, vl);

            int advanced = (int)__riscv_vcpop_m_b32(m_prefix, vl);
            if (advanced == 0) {
                break;
            }

            vfloat32m1_t vclamp = __riscv_vfmin_vf_f32m1(vx, pivot2, vl);
            vright_sum = __riscv_vfadd_vv_f32m1_m(m_prefix, vright_sum, vclamp, vl);
            __riscv_vsse32_v_f32m1_m(m_prefix, a + (ptrdiff_t)rp * stride, neg_byte_stride, vclamp, vl);

            rp -= advanced;
            if (advanced < (int)vl) {
                break;
            }
        }

        if (lp < rp) {
            int li = lp * stride;
            int ri = rp * stride;
            float t = a[li];
            a[li] = a[ri];
            a[ri] = t;
            lp++;
            rp--;
        }
    }

    vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vls = __riscv_vfredusum_vs_f32m1_f32m1(vleft_sum, v0, vlmax);
    vfloat32m1_t vrs = __riscv_vfredusum_vs_f32m1_f32m1(vright_sum, v0, vlmax);
    float left_acc = __riscv_vfmv_f_s_f32m1_f32(vls);
    float right_acc = __riscv_vfmv_f_s_f32m1_f32(vrs);

    *sum_le = left_acc;
    *sum_gt = right_acc;
    return lp;
}

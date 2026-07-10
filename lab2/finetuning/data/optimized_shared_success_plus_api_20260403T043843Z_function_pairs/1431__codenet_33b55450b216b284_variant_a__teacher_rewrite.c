/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1431
 * Dataset record id: teacher::codenet_33b55450b216b284_variant_a::grounded_direct_v1
 * sample_id: codenet_33b55450b216b284_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int transform_strided_array_if_ordered(const int *B, int lb, const int *C, int lc,
                                       float *x, int n, int stride, float *sum_out) {
    if (!B || !C || !x || !sum_out || lb <= 0 || lc <= 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int score = 0;
    for (int i = 0; i < lb; ++i) {
        score += (B[i] > 0) ? 2 : 0;
        if (i > 0 && B[i] > B[i - 1]) {
            score += 1;
        }
    }
    for (int i = 0; i < lc; ++i) {
        score += (C[i] & 1) ? 1 : 0;
        if (i > 0 && C[i] > C[i - 1]) {
            score += 1;
        }
    }

    int ordered_mode = 0;
    if (score > 10) {
        ordered_mode = 1;
        for (int i = 0; i < lb - 1; ++i) {
            if (B[i] >= B[i + 1]) {
                ordered_mode = 0;
                break;
            }
        }
        if (ordered_mode) {
            for (int i = 0; i < lc - 1; ++i) {
                if (C[i] >= C[i + 1]) {
                    ordered_mode = 0;
                    break;
                }
            }
        }
    }

    float acc = 0.0f;
    int pos = 0;
    for (int i = 0; i < n; ++i) {
        int b = B[i % lb];
        int c = C[(i * 3) % lc];
        float v = x[pos];

        if (ordered_mode) {
            if (((b + c) & 1) == 0) {
                v += 0.5f * (float)(b - c);
            } else {
                v -= 0.25f * (float)(b + c);
            }
        } else {
            if (b > c) {
                v += 0.1f * (float)(b - c);
            } else {
                v -= 0.1f * (float)(c - b);
            }
        }

        x[pos] = v;
        acc += v;
        pos += stride;
    }

    *sum_out = acc;
    return ordered_mode;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int transform_strided_array_if_ordered(const int *B, int lb, const int *C, int lc, float *x,
                                      int n, int stride, float *sum_out)
{
    if (!B || !C || !x || !sum_out || lb <= 0 || lc <= 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int score = 0;
    for (int i = 0; i < lb; ++i) {
        score += (B[i] > 0) ? 2 : 0;
        if (i > 0 && B[i] > B[i - 1]) {
            score += 1;
        }
    }
    for (int i = 0; i < lc; ++i) {
        score += (C[i] & 1) ? 1 : 0;
        if (i > 0 && C[i] > C[i - 1]) {
            score += 1;
        }
    }

    int ordered_mode = 0;
    if (score > 10) {
        ordered_mode = 1;
        for (int i = 0; i < lb - 1; ++i) {
            if (B[i] >= B[i + 1]) {
                ordered_mode = 0;
                break;
            }
        }
        if (ordered_mode) {
            for (int i = 0; i < lc - 1; ++i) {
                if (C[i] >= C[i + 1]) {
                    ordered_mode = 0;
                    break;
                }
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    int i = 0;
    int pos = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t voff = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(voff, (uint32_t)i, vl);

        vuint32m1_t idxB = __riscv_vremu_vx_u32m1(vidx, (uint32_t)lb, vl);
        vuint32m1_t idxC = __riscv_vremu_vx_u32m1(__riscv_vmul_vx_u32m1(vidx, 3u, vl), (uint32_t)lc, vl);

        vuint32m1_t offB = __riscv_vsll_vx_u32m1(idxB, 2, vl);
        vuint32m1_t offC = __riscv_vsll_vx_u32m1(idxC, 2, vl);

        vint32m1_t vB = __riscv_vluxei32_v_i32m1((const int32_t *)B, offB, vl);
        vint32m1_t vC = __riscv_vluxei32_v_i32m1((const int32_t *)C, offC, vl);

        vfloat32m1_t vdelta;
        if (ordered_mode) {
            vint32m1_t vs = __riscv_vadd_vv_i32m1(vB, vC, vl);
            vint32m1_t vpar = __riscv_vand_vx_i32m1(vs, 1, vl);
            vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vpar, 0, vl);

            vint32m1_t vdiff_i = __riscv_vsub_vv_i32m1(vB, vC, vl);
            vfloat32m1_t vdiff = __riscv_vfcvt_f_x_v_f32m1(vdiff_i, vl);
            vfloat32m1_t veven = __riscv_vfmul_vf_f32m1(vdiff, 0.5f, vl);

            vfloat32m1_t vsf = __riscv_vfcvt_f_x_v_f32m1(vs, vl);
            vfloat32m1_t vodd = __riscv_vfmul_vf_f32m1(vsf, -0.25f, vl);

            vdelta = __riscv_vmerge_vvm_f32m1(vodd, veven, meven, vl);
        } else {
            vint32m1_t vdiff_i = __riscv_vsub_vv_i32m1(vB, vC, vl);
            vfloat32m1_t vdiff = __riscv_vfcvt_f_x_v_f32m1(vdiff_i, vl);
            vdelta = __riscv_vfmul_vf_f32m1(vdiff, 0.1f, vl);
        }

        float *xbase = x + pos;
        vfloat32m1_t vx = __riscv_vlse32_v_f32m1(xbase, byte_stride, vl);
        vfloat32m1_t vnew = __riscv_vfadd_vv_f32m1(vx, vdelta, vl);
        __riscv_vsse32_v_f32m1(xbase, byte_stride, vnew, vl);

        vacc = __riscv_vfadd_vv_f32m1(vacc, vnew, vl);

        i += (int)vl;
        pos += stride * (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vrsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    float acc = __riscv_vfmv_f_s_f32m1_f32(vrsum);

    *sum_out = acc;
    return ordered_mode;
}

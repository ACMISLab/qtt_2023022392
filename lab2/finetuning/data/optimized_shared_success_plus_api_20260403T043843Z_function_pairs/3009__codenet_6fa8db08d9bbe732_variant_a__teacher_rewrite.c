/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3009
 * Dataset record id: teacher::codenet_6fa8db08d9bbe732_variant_a::grounded_direct_v1
 * sample_id: codenet_6fa8db08d9bbe732_variant_a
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
int lanewise_min_reorder(int *a, int n, int stride, long long *score) {
    if (a == 0 || score == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int swaps = 0;

    for (int lane = 0; lane < stride && lane < n; ++lane) {
        for (int i = lane; i + stride < n; i += stride) {
            int min_idx = i;
            int min_val = *(a + i);

            for (int j = i + stride; j < n; j += stride) {
                int cur = *(a + j);
                if (cur < min_val) {
                    min_val = cur;
                    min_idx = j;
                }
            }

            if (min_idx != i) {
                int tmp = *(a + i);
                *(a + i) = *(a + min_idx);
                *(a + min_idx) = tmp;
                ++swaps;
            }
        }
    }

    long long acc = 0;
    for (int lane = 0; lane < stride && lane < n; ++lane) {
        int lane_ref = *(a + lane);
        for (int j = lane; j < n; j += stride) {
            int v = *(a + j);
            if (v >= lane_ref) {
                acc += (long long)(v - lane_ref);
            } else {
                acc += (long long)(lane_ref - v) / 2;
                lane_ref = v;
            }
        }
    }

    *score = acc;
    return swaps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int lanewise_min_reorder(int *a, int n, int stride, long long *score)
{
    if (a == 0 || score == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int swaps = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int lane = 0; lane < stride && lane < n; ++lane) {
        for (int i = lane; i + stride < n; i += stride) {
            int j = i;
            int rem_total = (n - 1 - j) / stride + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem_total);
            size_t vlmax = vl;

            vint32m1_t vmin_val = __riscv_vlse32_v_i32m1(a + j, byte_stride, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vmin_idx =
                __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl), (uint32_t)j, vl);

            j += (int)vl * stride;
            while (j < n) {
                int rem = (n - 1 - j) / stride + 1;
                size_t vl2 = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t vcur = __riscv_vlse32_v_i32m1(a + j, byte_stride, vl2);
                vuint32m1_t vid2 = __riscv_vid_v_u32m1(vl2);
                vuint32m1_t vidx2 =
                    __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid2, (uint32_t)stride, vl2), (uint32_t)j, vl2);

                vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vcur, vmin_val, vl2);
                vmin_val = __riscv_vmerge_vvm_i32m1(vmin_val, vcur, m_lt, vl2);
                vmin_idx = __riscv_vmerge_vvm_u32m1(vmin_idx, vidx2, m_lt, vl2);
                j += (int)vl2 * stride;
            }

            vint32m1_t vinit_min = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);
            vint32m1_t vred_min = __riscv_vredmin_vs_i32m1_i32m1(vmin_val, vinit_min, vlmax);
            int min_val = __riscv_vmv_x_s_i32m1_i32(vred_min);

            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vmin_val, min_val, vlmax);
            vbool32_t m_ne = __riscv_vmnot_m_b32(m_eq, vlmax);
            vuint32m1_t vidx_masked = __riscv_vmerge_vxm_u32m1(vmin_idx, 0xffffffffu, m_ne, vlmax);
            vuint32m1_t vinit_idx = __riscv_vmv_v_x_u32m1(0xffffffffu, vlmax);
            vuint32m1_t vred_idx = __riscv_vredminu_vs_u32m1_u32m1(vidx_masked, vinit_idx, vlmax);
            int min_idx = (int)__riscv_vmv_x_s_u32m1_u32(vred_idx);

            if (min_idx != i) {
                int tmp = a[i];
                a[i] = a[min_idx];
                a[min_idx] = tmp;
                ++swaps;
            }
        }
    }

    long long acc = 0;
    for (int lane = 0; lane < stride && lane < n; ++lane) {
        int lane_ref = a[lane];
        for (int j = lane; j < n; j += stride) {
            int v = a[j];
            if (v >= lane_ref) {
                acc += (long long)(v - lane_ref);
            } else {
                acc += (long long)(lane_ref - v) / 2;
                lane_ref = v;
            }
        }
    }

    *score = acc;
    return swaps;
}

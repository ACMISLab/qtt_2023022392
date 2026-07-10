/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3401
 * Dataset record id: teacher::codenet_8138fd2f13e15907_variant_a::grounded_direct_v1
 * sample_id: codenet_8138fd2f13e15907_variant_a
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
int bounded_stride_conditional_sum(const int *arr, int n, int from, int depth, int stride, int limit, int *selected) {
    if (arr == 0 || selected == 0 || n <= 0 || depth <= 0 || stride <= 0) {
        return 0;
    }
    if (from < -1) {
        from = -1;
    }
    if (from >= n) {
        return 0;
    }

    int sum = 0;
    int last = from;
    int picked = 0;

    for (int d = 0; d < depth; ++d) {
        int best_idx = -1;
        int best_score = 0;

        for (int i = last + 1; i < n; i += stride) {
            int v = arr[i];
            int score = v - (i - last);
            if (sum + v <= limit && (best_idx < 0 || score > best_score)) {
                best_idx = i;
                best_score = score;
            }
        }

        if (best_idx < 0) {
            break;
        }

        selected[picked++] = best_idx;
        sum += arr[best_idx];
        last = best_idx;
    }

    for (int i = picked; i < depth; ++i) {
        selected[i] = -1;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bounded_stride_conditional_sum(const int *arr, int n, int from, int depth, int stride, int limit, int *selected)
{
    const int32_t i32_min = (-2147483647 - 1);
    if (arr == 0 || selected == 0 || n <= 0 || depth <= 0 || stride <= 0) {
        return 0;
    }
    if (from < -1) {
        from = -1;
    }
    if (from >= n) {
        return 0;
    }

    int sum = 0;
    int last = from;
    int picked = 0;
    long byte_stride = (long)stride * (long)sizeof(int);

    for (int d = 0; d < depth; ++d) {
        int best_idx = -1;
        int best_score = 0;

        int start = last + 1;
        if (start >= n) {
            break;
        }

        int count = (n - 1 - start) / stride + 1;
        int avail = limit - sum;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vmax = __riscv_vmv_v_x_i32m1(i32_min, vlmax);

        for (int i = 0; i < count;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vint32m1_t vv = __riscv_vlse32_v_i32m1(arr + start + i * stride, byte_stride, vl);

            vbool32_t m_ok = __riscv_vmsle_vx_i32m1_b32(vv, avail, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vpos = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t voff = __riscv_vmul_vx_u32m1(vpos, (uint32_t)stride, vl);
            vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(voff, (uint32_t)start, vl);
            vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);

            vint32m1_t vdist = __riscv_vsub_vx_i32m1(vidx, last, vl);
            vint32m1_t vscore = __riscv_vsub_vv_i32m1(vv, vdist, vl);

            vbool32_t m_inv = __riscv_vmnot_m_b32(m_ok, vl);
            vint32m1_t vmasked = __riscv_vmerge_vxm_i32m1(vscore, i32_min, m_inv, vl);

            vmax = __riscv_vmax_vv_i32m1_tu(vmax, vmax, vmasked, vl);

            i += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(i32_min, (size_t)1);
        vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, vinit, vlmax);
        best_score = __riscv_vmv_x_s_i32m1_i32(vred);

        if (best_score != i32_min) {
            for (int i = 0; i < count;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
                vint32m1_t vv = __riscv_vlse32_v_i32m1(arr + start + i * stride, byte_stride, vl);

                vbool32_t m_ok = __riscv_vmsle_vx_i32m1_b32(vv, avail, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vpos = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
                vuint32m1_t voff = __riscv_vmul_vx_u32m1(vpos, (uint32_t)stride, vl);
                vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(voff, (uint32_t)start, vl);
                vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);

                vint32m1_t vdist = __riscv_vsub_vx_i32m1(vidx, last, vl);
                vint32m1_t vscore = __riscv_vsub_vv_i32m1(vv, vdist, vl);

                vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vscore, best_score, vl);
                vbool32_t m_pick = __riscv_vmand_mm_b32(m_ok, m_eq, vl);
                long first = __riscv_vfirst_m_b32(m_pick, vl);
                if (first >= 0) {
                    best_idx = start + (i + (int)first) * stride;
                    break;
                }

                i += (int)vl;
            }
        }

        if (best_idx < 0) {
            break;
        }

        selected[picked++] = best_idx;
        sum += arr[best_idx];
        last = best_idx;
    }

    for (int i = picked; i < depth; ++i) {
        selected[i] = -1;
    }

    return sum;
}

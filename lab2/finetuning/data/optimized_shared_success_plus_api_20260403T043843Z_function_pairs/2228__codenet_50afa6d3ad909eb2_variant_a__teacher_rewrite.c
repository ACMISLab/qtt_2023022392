/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2228
 * Dataset record id: teacher::codenet_50afa6d3ad909eb2_variant_a::grounded_direct_v1
 * sample_id: codenet_50afa6d3ad909eb2_variant_a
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
int select_stride_candidates(const int *arr, int n, int stride, int k, int *state, int *selected_sum) {
    if (arr == 0 || state == 0 || selected_sum == 0 || n <= 0 || stride <= 0 || k <= 0) {
        return 0;
    }

    int taken = 0;
    int sum = 0;

    for (int pass = 0; pass < k; ++pass) {
        int best_idx = -1;
        int best_val = 0;

        for (int j = pass % stride; j < n; j += stride) {
            if (state[j] != 0) {
                continue;
            }
            int v = arr[j];
            if (v <= 0) {
                continue;
            }
            if (best_idx < 0 || v < best_val || (v == best_val && j < best_idx)) {
                best_idx = j;
                best_val = v;
            }
        }

        if (best_idx < 0) {
            break;
        }

        state[best_idx] = 1;
        sum += best_val;
        taken++;

        for (int j = best_idx + stride; j < n; j += stride) {
            if (state[j] == 0 && arr[j] >= best_val * 2) {
                state[j] = -1;
            }
        }
    }

    *selected_sum = sum;
    return taken;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_stride_candidates(const int *arr, int n, int stride, int k, int *state, int *selected_sum)
{
    if (arr == 0 || state == 0 || selected_sum == 0 || n <= 0 || stride <= 0 || k <= 0) {
        return 0;
    }

    int taken = 0;
    int sum = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    for (int pass = 0; pass < k; ++pass) {
        int best_idx = -1;
        int best_val = 0;

        int start = pass % stride;
        if (start < n) {
            int count = ((n - 1 - start) / stride) + 1;
            vint32m1_t vbest_val = __riscv_vmv_v_x_i32m1(2147483647, vlmax);
            vuint32m1_t vbest_idx = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vlmax);

            for (int i = 0; i < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
                vint32m1_t varr = __riscv_vlse32_v_i32m1((const int32_t *)(arr + start + i * stride), byte_stride, vl);
                vint32m1_t vstate = __riscv_vlse32_v_i32m1((const int32_t *)(state + start + i * stride), byte_stride, vl);

                vbool32_t mstate0 = __riscv_vmseq_vx_i32m1_b32(vstate, 0, vl);
                vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(varr, 0, vl);
                vbool32_t melig = __riscv_vmand_mm_b32(mstate0, mpos, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
                vid = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
                vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)start, vl);

                vint32m1_t vfill_val = __riscv_vmv_v_x_i32m1(2147483647, vl);
                vuint32m1_t vfill_idx = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vl);

                vint32m1_t vval = __riscv_vmerge_vvm_i32m1(vfill_val, varr, melig, vl);
                vuint32m1_t vidx = __riscv_vmerge_vvm_u32m1(vfill_idx, vid, melig, vl);

                vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vval, vbest_val, vl);
                vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(vval, vbest_val, vl);
                vbool32_t midxlt = __riscv_vmsltu_vv_u32m1_b32(vidx, vbest_idx, vl);
                vbool32_t meq_idx = __riscv_vmand_mm_b32(meq, midxlt, vl);
                vbool32_t mbetter = __riscv_vmor_mm_b32(mlt, meq_idx, vl);

                vbest_val = __riscv_vmerge_vvm_i32m1(vbest_val, vval, mbetter, vl);
                vbest_idx = __riscv_vmerge_vvm_u32m1(vbest_idx, vidx, mbetter, vl);

                i += (int)vl;
            }

            int val_buf[vlmax];
            unsigned int idx_buf[vlmax];
            __riscv_vse32_v_i32m1((int32_t *)val_buf, vbest_val, vlmax);
            __riscv_vse32_v_u32m1((uint32_t *)idx_buf, vbest_idx, vlmax);

            int best_val_i = 2147483647;
            unsigned int best_idx_u = 0xFFFFFFFFu;
            for (size_t lane = 0; lane < vlmax; ++lane) {
                int v = val_buf[lane];
                unsigned int j = idx_buf[lane];
                if (v < best_val_i || (v == best_val_i && j < best_idx_u)) {
                    best_val_i = v;
                    best_idx_u = j;
                }
            }

            if (best_idx_u != 0xFFFFFFFFu) {
                best_idx = (int)best_idx_u;
                best_val = best_val_i;
            }
        }

        if (best_idx < 0) {
            break;
        }

        state[best_idx] = 1;
        sum += best_val;
        taken++;

        int start2 = best_idx + stride;
        if (start2 < n) {
            int threshold = best_val * 2;
            int count2 = ((n - 1 - start2) / stride) + 1;

            for (int i = 0; i < count2; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count2 - i));
                vint32m1_t varr = __riscv_vlse32_v_i32m1((const int32_t *)(arr + start2 + i * stride), byte_stride, vl);
                vint32m1_t vstate = __riscv_vlse32_v_i32m1((const int32_t *)(state + start2 + i * stride), byte_stride, vl);
                vbool32_t mstate0 = __riscv_vmseq_vx_i32m1_b32(vstate, 0, vl);
                vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(varr, threshold, vl);
                vbool32_t mset = __riscv_vmand_mm_b32(mstate0, mge, vl);
                vint32m1_t vminus1 = __riscv_vmv_v_x_i32m1(-1, vl);
                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vstate, vminus1, mset, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(state + start2 + i * stride), byte_stride, vout, vl);

                i += (int)vl;
            }
        }
    }

    *selected_sum = sum;
    return taken;
}

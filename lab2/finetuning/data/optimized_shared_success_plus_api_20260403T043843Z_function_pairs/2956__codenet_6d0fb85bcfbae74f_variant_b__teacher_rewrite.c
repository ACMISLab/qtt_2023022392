/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2956
 * Dataset record id: teacher::codenet_6d0fb85bcfbae74f_variant_b::grounded_direct_v1
 * sample_id: codenet_6d0fb85bcfbae74f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int compute_chain_schedule_cost(const int *dims, int matrix_count, int *cost, int *split, int ld)
{
    if (!dims || !cost || !split || matrix_count <= 0 || ld < matrix_count) {
        return -1;
    }

    for (int i = 0; i <= matrix_count; ++i) {
        if (dims[i] <= 0) {
            return -1;
        }
    }

    for (int i = 0; i < matrix_count; ++i) {
        for (int j = 0; j < matrix_count; ++j) {
            cost[i * ld + j] = 0;
            split[i * ld + j] = -1;
        }
    }

    for (int span = 2; span <= matrix_count; ++span) {
        for (int i = 0; i + span - 1 < matrix_count; ++i) {
            int j = i + span - 1;
            long long best = 0x7fffffffffffffffLL;
            int best_k = i;

            for (int k = i; k < j; ++k) {
                long long left = (long long)cost[i * ld + k];
                long long right = (long long)cost[(k + 1) * ld + j];
                long long merge = (long long)dims[i] * dims[k + 1] * dims[j + 1];
                long long candidate = left + right + merge;

                if (candidate < best) {
                    best = candidate;
                    best_k = k;
                }
            }

            cost[i * ld + j] = (best > 2147483647LL) ? 2147483647 : (int)best;
            split[i * ld + j] = best_k;
        }
    }

    return cost[matrix_count - 1];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_chain_schedule_cost(const int *dims, int matrix_count, int *cost, int *split, int ld)
{
    if (!dims || !cost || !split || matrix_count <= 0 || ld < matrix_count) {
        return -1;
    }

    for (int i = 0; i <= matrix_count; ++i) {
        if (dims[i] <= 0) {
            return -1;
        }
    }

    for (int i = 0; i < matrix_count; ++i) {
        int *cost_row = cost + i * ld;
        int *split_row = split + i * ld;
        for (int j = 0; j < matrix_count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(matrix_count - j));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(cost_row + j, vzero, vl);
            __riscv_vse32_v_i32m1(split_row + j, vneg1, vl);
            j += (int)vl;
        }
    }

    for (int span = 2; span <= matrix_count; ++span) {
        for (int i = 0; i + span - 1 < matrix_count; ++i) {
            int j = i + span - 1;
            long long best = 0x7fffffffffffffffLL;
            int best_k = i;
            const int dims_i = dims[i];
            const int dims_j1 = dims[j + 1];
            ptrdiff_t right_stride = (ptrdiff_t)ld * (ptrdiff_t)sizeof(int);

            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(j - i));
            vint64m2_t vbest = __riscv_vmv_v_x_i64m2(0x7fffffffffffffffLL, vlmax);
            vuint32m1_t vidx = __riscv_vmv_v_x_u32m1(0, vlmax);

            for (int k = i; k < j; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(j - k));
                const vint32m1_t vleft = __riscv_vle32_v_i32m1(cost + i * ld + k, vl);
                const vint32m1_t vright = __riscv_vlse32_v_i32m1(cost + (k + 1) * ld + j, right_stride, vl);
                const vint32m1_t vdim = __riscv_vle32_v_i32m1(dims + (k + 1), vl);

                vint64m2_t vmerge = __riscv_vwmul_vx_i64m2(vdim, dims_i, vl);
                vmerge = __riscv_vmul_vx_i64m2(vmerge, (long long)dims_j1, vl);

                const vint64m2_t vleft64 = __riscv_vsext_vf2_i64m2(vleft, vl);
                const vint64m2_t vright64 = __riscv_vsext_vf2_i64m2(vright, vl);

                vint64m2_t vcand = __riscv_vadd_vv_i64m2(vmerge, vleft64, vl);
                vcand = __riscv_vadd_vv_i64m2(vcand, vright64, vl);

                const vbool32_t mlt = __riscv_vmslt_vv_i64m2_b32(vcand, vbest, vl);
                vbest = __riscv_vmerge_vvm_i64m2(vbest, vcand, mlt, vl);

                const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                const vuint32m1_t vkk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
                vidx = __riscv_vmerge_vvm_u32m1(vidx, vkk, mlt, vl);

                k += (int)vl;
            }

            const vint64m1_t red = __riscv_vredmin_vs_i64m2_i64m1(vbest, __riscv_vmv_v_x_i64m1(0x7fffffffffffffffLL, 1), vlmax);
            best = __riscv_vmv_x_s_i64m1_i64(red);
            const vbool32_t meq = __riscv_vmseq_vx_i64m2_b32(vbest, best, vlmax);

            const vuint32m1_t vfill = __riscv_vmv_v_x_u32m1(~(uint32_t)0, vlmax);
            const vuint32m1_t vidx_masked = __riscv_vmerge_vvm_u32m1(vfill, vidx, meq, vlmax);
            const vuint32m1_t redk = __riscv_vredminu_vs_u32m1_u32m1(vidx_masked, __riscv_vmv_v_x_u32m1(~(uint32_t)0, 1), vlmax);
            best_k = (int)__riscv_vmv_x_s_u32m1_u32(redk);

            cost[i * ld + j] = (best > 2147483647LL) ? 2147483647 : (int)best;
            split[i * ld + j] = best_k;
        }
    }

    return cost[matrix_count - 1];
}

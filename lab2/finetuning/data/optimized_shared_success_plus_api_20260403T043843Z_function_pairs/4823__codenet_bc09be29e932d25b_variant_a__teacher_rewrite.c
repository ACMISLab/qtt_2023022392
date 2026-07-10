/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4823
 * Dataset record id: teacher::codenet_bc09be29e932d25b_variant_a::grounded_direct_v1
 * sample_id: codenet_bc09be29e932d25b_variant_a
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
int count_stride_prefix_matches(const int *data, int n, int stride, int max_pick, int target, int *lane_sum) {
    if (data == 0 || lane_sum == 0 || n <= 0 || stride <= 0 || max_pick <= 0) {
        return 0;
    }

    int matches = 0;
    for (int lane = 0; lane < stride; ++lane) {
        int current = 0;
        int used = 0;

        for (int idx = lane; idx < n && used < max_pick; idx += stride) {
            int candidate = current + *(data + idx);
            if (candidate <= target) {
                current = candidate;
                ++used;
                if (current == target) {
                    ++matches;
                }
            } else {
                break;
            }
        }

        lane_sum[lane] = current;
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_prefix_matches(const int *data, int n, int stride, int max_pick, int target, int *lane_sum)
{
    if (data == 0 || lane_sum == 0 || n <= 0 || stride <= 0 || max_pick <= 0) {
        return 0;
    }

    int matches = 0;

    for (int lane_base = 0; lane_base < stride; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(stride - lane_base));

        vuint32m1_t voff = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vlane = __riscv_vadd_vx_u32m1(voff, (uint32_t)lane_base, vl);

        vbool32_t vactive = __riscv_vmsltu_vx_u32m1_b32(vlane, (uint32_t)n, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

        vint32m1_t vcur = vzero;
        vint32m1_t vmatch = vzero;

        for (int pick = 0; pick < max_pick; ++pick) {
            int pick_stride = pick * stride;
            int thresh = n - pick_stride;
            if (thresh <= lane_base) {
                break;
            }

            vbool32_t vin = __riscv_vmsltu_vx_u32m1_b32(vlane, (uint32_t)thresh, vl);
            vbool32_t vstep = __riscv_vmand_mm_b32(vactive, vin, vl);

            if (__riscv_vcpop_m_b32(vstep, vl) == 0) {
                break;
            }

            const int32_t *ptr = (const int32_t *)(data + pick_stride + lane_base);
            vint32m1_t vdata = __riscv_vle32_v_i32m1_m(vin, ptr, vl);
            vint32m1_t vcand = __riscv_vadd_vv_i32m1(vcur, vdata, vl);

            vbool32_t vle = __riscv_vmsle_vx_i32m1_b32(vcand, target, vl);
            vbool32_t vupd = __riscv_vmand_mm_b32(vstep, vle, vl);

            vcur = __riscv_vmerge_vvm_i32m1(vcur, vcand, vupd, vl);

            vbool32_t veq = __riscv_vmseq_vx_i32m1_b32(vcand, target, vl);
            vbool32_t vhit = __riscv_vmand_mm_b32(vupd, veq, vl);

            vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, vhit, vl);
            vmatch = __riscv_vadd_vv_i32m1(vmatch, vinc, vl);

            vactive = vupd;
        }

        __riscv_vse32_v_i32m1((int32_t *)(lane_sum + lane_base), vcur, vl);

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmatch, vzero, vl);
        int32_t chunk_sum = 0;
        __riscv_vse32_v_i32m1(&chunk_sum, vred, 1);
        matches += (int)chunk_sum;

        lane_base += (int)vl;
    }

    return matches;
}

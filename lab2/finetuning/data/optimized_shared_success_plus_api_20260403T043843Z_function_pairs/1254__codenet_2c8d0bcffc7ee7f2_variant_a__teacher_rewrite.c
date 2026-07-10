/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1254
 * Dataset record id: teacher::codenet_2c8d0bcffc7ee7f2_variant_a::grounded_direct_v1
 * sample_id: codenet_2c8d0bcffc7ee7f2_variant_a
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
int count_quadruple_target_strided(const int *values, int length, int stride, int target, int *lane_hits, int lane_count) {
    if (values == 0 || lane_hits == 0 || length <= 0 || stride <= 0 || lane_count <= 0) {
        return 0;
    }

    for (int i = 0; i < lane_count; ++i) {
        lane_hits[i] = 0;
    }

    int total = 0;
    for (int a = 0, ai = 0; a < length; a += stride, ++ai) {
        int va = values[a];
        for (int b = a + stride, bi = ai + 1; b < length; b += stride, ++bi) {
            int vab = va + values[b];
            for (int c = b + stride, ci = bi + 1; c < length; c += stride, ++ci) {
                int vabc = vab + values[c];
                for (int d = c + stride, di = ci + 1; d < length; d += stride, ++di) {
                    int sum = vabc + values[d];
                    int lane = (ai + bi + ci + di) % lane_count;

                    if (sum == target) {
                        ++total;
                        lane_hits[lane] += 2;
                    } else if (sum < target && target - sum <= stride) {
                        lane_hits[lane] -= 1;
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_quadruple_target_strided(const int *values, int length, int stride, int target, int *lane_hits, int lane_count)
{
    if (values == 0 || lane_hits == 0 || length <= 0 || stride <= 0 || lane_count <= 0) {
        return 0;
    }

    for (int i = 0; i < lane_count; ++i) {
        lane_hits[i] = 0;
    }

    int total = 0;
    long byte_stride = (long)stride * (long)sizeof(int);

    for (int a = 0, ai = 0; a < length; a += stride, ++ai) {
        int va = values[a];
        for (int b = a + stride, bi = ai + 1; b < length; b += stride, ++bi) {
            int vab = va + values[b];
            for (int c = b + stride, ci = bi + 1; c < length; c += stride, ++ci) {
                int vabc = vab + values[c];
                int d_start = c + stride;
                if (d_start >= length) {
                    continue;
                }

                int remaining = ((length - 1 - d_start) / stride) + 1;
                const int *d_ptr = values + d_start;
                int lane_pos = (ai + bi + ci + (ci + 1)) % lane_count;

                size_t vlmax = __riscv_vsetvl_e32m1((size_t)lane_count);
                vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

                while (remaining > 0) {
                    int max_contig = lane_count - lane_pos;
                    size_t avl = (size_t)remaining;
                    if ((int)avl > max_contig) {
                        avl = (size_t)max_contig;
                    }
                    size_t vl = __riscv_vsetvl_e32m1(avl);
                    vint32m1_t vd = __riscv_vlse32_v_i32m1(d_ptr, byte_stride, vl);
                    vint32m1_t vsum = __riscv_vadd_vx_i32m1(vd, vabc, vl);

                    vbool32_t mmatch = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);

                    vint32m1_t vdiff = __riscv_vrsub_vx_i32m1(vsum, target, vl);
                    vbool32_t mnear = __riscv_vmslt_vx_i32m1_b32(vsum, target, vl);
                    vbool32_t mdiff = __riscv_vmsle_vx_i32m1_b32(vdiff, stride, vl);
                    mnear = __riscv_vmand_mm_b32(mnear, mdiff, vl);

                    vint32m1_t vdelta = __riscv_vmv_v_x_i32m1(0, vl);
                    vdelta = __riscv_vmerge_vxm_i32m1(vdelta, -1, mnear, vl);
                    vdelta = __riscv_vmerge_vxm_i32m1(vdelta, 2, mmatch, vl);

                    vint32m1_t vhits = __riscv_vle32_v_i32m1((const int32_t *)(lane_hits + lane_pos), vl);
                    vhits = __riscv_vadd_vv_i32m1(vhits, vdelta, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(lane_hits + lane_pos), vhits, vl);

                    vint32m1_t vaddc = __riscv_vmv_v_x_i32m1(0, vl);
                    vaddc = __riscv_vmerge_vxm_i32m1(vaddc, 1, mmatch, vl);
                    vcnt = __riscv_vadd_vv_i32m1(vcnt, vaddc, vl);

                    int step = (int)vl;
                    d_ptr += step * stride;
                    remaining -= step;
                    lane_pos += step;
                    if (lane_pos == lane_count) {
                        lane_pos = 0;
                    }
                }

                vint32m1_t vtot0 = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vtot0, vlmax);
                total += (int)__riscv_vmv_x_s_i32m1_i32(vtot);
            }
        }
    }

    return total;
}

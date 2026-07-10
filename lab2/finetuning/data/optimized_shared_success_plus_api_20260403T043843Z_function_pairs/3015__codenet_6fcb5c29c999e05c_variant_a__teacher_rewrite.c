/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3015
 * Dataset record id: teacher::codenet_6fcb5c29c999e05c_variant_a::grounded_direct_v1
 * sample_id: codenet_6fcb5c29c999e05c_variant_a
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
unsigned int count_strided_sum_matches(const int *arr0, const int *arr1, unsigned int len, unsigned int stride, int a, int b, int target, unsigned int *lane_hits)
{
    if (arr0 == 0 || arr1 == 0 || stride == 0) {
        return 0;
    }

    unsigned int total_hits = 0;
    for (unsigned int lane = 0; lane < stride; ++lane) {
        unsigned int local_hits = 0;
        for (unsigned int idx = lane; idx < len; idx += stride) {
            int sum = a + b + arr0[idx] + arr1[idx];
            if (sum == target) {
                ++local_hits;
            } else if (sum < target && idx + stride < len) {
                int adjusted = a + b + arr0[idx + stride] + arr1[idx];
                if (adjusted == target) {
                    ++local_hits;
                }
            }
        }
        if (lane_hits != 0) {
            lane_hits[lane] = local_hits;
        }
        total_hits += local_hits;
    }

    return total_hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int count_strided_sum_matches(const int *arr0, const int *arr1, unsigned int len, unsigned int stride, int a, int b, int target, unsigned int *lane_hits)
{
    if (arr0 == 0 || arr1 == 0 || stride == 0) {
        return 0;
    }

    unsigned int total_hits = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int ab = a + b;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (unsigned int lane = 0; lane < stride; ++lane) {
        unsigned int local_hits = 0;
        unsigned int count = 0;

        if (lane < len) {
            count = 1u + (len - 1u - lane) / stride;
        }

        if (count == 1u) {
            const size_t idx = (size_t)lane;
            const int sum = ab + arr0[idx] + arr1[idx];
            local_hits = (sum == target);
        } else if (count > 1u) {
            const unsigned int vec_count = count - 1u;
            const int *p0 = arr0 + lane;
            const int *p1 = arr1 + lane;

            vuint32m1_t acc = __riscv_vmv_v_x_u32m1(0, vlmax);

            for (unsigned int k = 0; k < vec_count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_count - k));
                const size_t base_off = (size_t)k * (size_t)stride;
                const int *base0 = p0 + base_off;
                const int *base1 = p1 + base_off;

                vint32m1_t v0 = __riscv_vlse32_v_i32m1(base0, byte_stride, vl);
                vint32m1_t v1 = __riscv_vlse32_v_i32m1(base1, byte_stride, vl);
                vint32m1_t vs = __riscv_vadd_vv_i32m1(v0, v1, vl);
                vs = __riscv_vadd_vx_i32m1(vs, ab, vl);

                vbool32_t mask_eq = __riscv_vmseq_vx_i32m1_b32(vs, target, vl);

                vint32m1_t v0n = __riscv_vlse32_v_i32m1(base0 + stride, byte_stride, vl);
                vint32m1_t vadj = __riscv_vadd_vv_i32m1(v0n, v1, vl);
                vadj = __riscv_vadd_vx_i32m1(vadj, ab, vl);

                vbool32_t mask_lt = __riscv_vmslt_vx_i32m1_b32(vs, target, vl);
                vbool32_t mask_adj_eq = __riscv_vmseq_vx_i32m1_b32(vadj, target, vl);
                vbool32_t mask_adj = __riscv_vmand_mm_b32(mask_lt, mask_adj_eq, vl);

                vuint32m1_t zero = __riscv_vmv_v_x_u32m1(0, vl);
                vuint32m1_t inc_eq = __riscv_vmerge_vxm_u32m1(zero, 1u, mask_eq, vl);
                vuint32m1_t inc_adj = __riscv_vmerge_vxm_u32m1(zero, 1u, mask_adj, vl);
                acc = __riscv_vadd_vv_u32m1(acc, inc_eq, vl);
                acc = __riscv_vadd_vv_u32m1(acc, inc_adj, vl);

                k += (unsigned int)vl;
            }

            vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(acc, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
            local_hits = __riscv_vmv_x_s_u32m1_u32(red);

            const size_t last_idx = (size_t)lane + (size_t)(count - 1u) * (size_t)stride;
            const int sum_last = ab + arr0[last_idx] + arr1[last_idx];
            local_hits += (sum_last == target);
        }

        if (lane_hits != 0) {
            lane_hits[lane] = local_hits;
        }
        total_hits += local_hits;
    }

    return total_hits;
}

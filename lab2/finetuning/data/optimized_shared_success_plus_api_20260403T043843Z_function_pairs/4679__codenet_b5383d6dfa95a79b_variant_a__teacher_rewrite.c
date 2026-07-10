/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4679
 * Dataset record id: teacher::codenet_b5383d6dfa95a79b_variant_a::grounded_direct_v1
 * sample_id: codenet_b5383d6dfa95a79b_variant_a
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
int count_strided_sum_combinations(const int *data, int len, int n, int target, int stride, int *lane_hits)
{
    int lane_count;
    int depth;
    int total;
    int i;
    int idx_stack[32];
    int next_stack[32];
    int sum_stack[32];

    if (data == 0 || len <= 0 || n <= 0 || n > 32 || stride <= 0) {
        return 0;
    }

    lane_count = (len + stride - 1) / stride;
    if (lane_hits != 0) {
        for (i = 0; i < lane_count; ++i) {
            lane_hits[i] = 0;
        }
    }

    depth = 0;
    next_stack[0] = 0;
    total = 0;

    while (depth >= 0) {
        int remain = n - depth - 1;
        int max_idx = len - 1 - remain * stride;
        int idx = next_stack[depth];
        int partial;

        if (idx > max_idx) {
            --depth;
            continue;
        }

        next_stack[depth] = idx + stride;
        partial = (depth == 0) ? *(data + idx) : (sum_stack[depth - 1] + *(data + idx));
        idx_stack[depth] = idx;
        sum_stack[depth] = partial;

        if (depth == n - 1) {
            if (partial == target) {
                ++total;
                if (lane_hits != 0) {
                    int lane = idx_stack[0] / stride;
                    if (lane >= 0 && lane < lane_count) {
                        lane_hits[lane] += 1;
                    }
                }
            }
        } else {
            ++depth;
            next_stack[depth] = idx + stride;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_sum_combinations(const int *data, int len, int n, int target, int stride, int *lane_hits)
{
    int lane_count;
    int depth;
    int total;
    int i;
    int idx_stack[32];
    int next_stack[32];
    int sum_stack[32];
    ptrdiff_t byte_stride;

    if (data == 0 || len <= 0 || n <= 0 || n > 32 || stride <= 0) {
        return 0;
    }

    lane_count = (len + stride - 1) / stride;
    if (lane_hits != 0) {
        for (i = 0; i < lane_count; ++i) {
            lane_hits[i] = 0;
        }
    }

    byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    depth = 0;
    next_stack[0] = 0;
    total = 0;

    while (depth >= 0) {
        int remain = n - depth - 1;
        int max_idx = len - 1 - remain * stride;
        int idx = next_stack[depth];

        if (idx > max_idx) {
            --depth;
            continue;
        }

        if (depth == n - 1) {
            int available = ((max_idx - idx) / stride) + 1;
            int processed = 0;
            int prefix = (depth == 0) ? 0 : sum_stack[depth - 1];
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)available);
            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (processed < available) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(available - processed));
                const int *base = data + idx + processed * stride;
                vint32m1_t vvals = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
                vint32m1_t vpartial = __riscv_vadd_vx_i32m1(vvals, (int32_t)prefix, vl);
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vpartial, (int32_t)target, vl);

                vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);
                if (lane_hits != 0 && depth == 0) {
                    int lane_base = (idx + processed * stride) / stride;
                    vint32m1_t vhits = __riscv_vle32_v_i32m1((const int32_t *)(lane_hits + lane_base), vl);
                    vhits = __riscv_vadd_vx_i32m1_m(m, vhits, 1, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(lane_hits + lane_base), vhits, vl);
                }

                processed += (int)vl;
            }

            {
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
                int local_hits = (int)__riscv_vmv_x_s_i32m1_i32(vred);

                if (local_hits != 0) {
                    total += local_hits;
                    if (lane_hits != 0 && depth != 0) {
                        int root_lane = idx_stack[0] / stride;
                        if (root_lane >= 0 && root_lane < lane_count) {
                            lane_hits[root_lane] += local_hits;
                        }
                    }
                }
            }

            next_stack[depth] = idx + processed * stride;
            continue;
        }

        next_stack[depth] = idx + stride;
        {
            int partial = (depth == 0) ? *(data + idx) : (sum_stack[depth - 1] + *(data + idx));
            idx_stack[depth] = idx;
            sum_stack[depth] = partial;
        }

        ++depth;
        next_stack[depth] = idx + stride;
    }

    return total;
}

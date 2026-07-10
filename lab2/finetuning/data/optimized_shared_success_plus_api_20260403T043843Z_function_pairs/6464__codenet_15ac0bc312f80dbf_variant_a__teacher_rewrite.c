/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6464
 * Dataset record id: teacher::codenet_15ac0bc312f80dbf_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_15ac0bc312f80dbf_variant_a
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
int stabilize_strided_series(int *data, int n, int stride, int max_jump, long long *sum_out)
{
    if (data == 0 || sum_out == 0 || n <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (max_jump < 0) {
        max_jump = -max_jump;
    }

    long long total = 0;
    int updates = 0;

    for (int offset = 0; offset < stride; ++offset) {
        int has_prev = 0;
        int prev = 0;

        for (int i = offset; i < n; i += stride) {
            int v = data[i];

            if (has_prev) {
                int high = prev + max_jump;
                int low = prev - max_jump;
                if (v > high) {
                    v = high;
                    ++updates;
                } else if (v < low) {
                    v = low;
                    ++updates;
                }
            } else {
                has_prev = 1;
            }

            if (i + stride < n && data[i + stride] < v - max_jump) {
                data[i + stride] = v - max_jump;
                ++updates;
            }

            data[i] = v;
            prev = v;
            total += v;
        }
    }

    *sum_out = total;
    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stabilize_strided_series(int *data, int n, int stride, int max_jump, long long *sum_out)
{
    if (data == 0 || sum_out == 0 || n <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (max_jump < 0) {
        max_jump = -max_jump;
    }

    long long total = 0;
    int updates = 0;
    for (int off_block = 0; off_block < stride && off_block < n;) {
        int block_avl = stride - off_block;
        int first_active = n - off_block;
        if (block_avl > first_active) {
            block_avl = first_active;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)block_avl);
        int lanes = (int)vl;

        int last_full_base = n - lanes;
        int end_base = off_block;
        if (off_block < last_full_base) {
            int max_k = (last_full_base - off_block) / stride;
            end_base = off_block + max_k * stride;
        }

        vint32m1_t vprev = __riscv_vmv_v_x_i32m1(0, vl);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

        /* First element per lane: no prev clamp. */
        {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(data + off_block), vl);

            int next_base = off_block + stride;
            if (next_base < n) {
                int remain_next = n - next_base;
                int lane_next = remain_next < lanes ? remain_next : lanes;
                size_t vl_next = __riscv_vsetvl_e32m1((size_t)lane_next);

                vint32m1_t vfloor = __riscv_vsub_vx_i32m1(v, max_jump, vl);
                vint32m1_t vnext = __riscv_vle32_v_i32m1((const int32_t *)(data + next_base), vl_next);
                vbool32_t mupd = __riscv_vmslt_vv_i32m1_b32(vnext, vfloor, vl_next);
                __riscv_vse32_v_i32m1_m(mupd, (int32_t *)(data + next_base), vfloor, vl_next);
                updates += (int)__riscv_vcpop_m_b32(mupd, vl_next);
            }

            __riscv_vse32_v_i32m1((int32_t *)(data + off_block), v, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(v, 0, vl), vl);
            vprev = v;
        }

        for (int base = off_block + stride; base <= end_base; base += stride) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(data + base), vl);

            vint32m1_t vhigh = __riscv_vadd_vx_i32m1(vprev, max_jump, vl);
            vint32m1_t vlow = __riscv_vsub_vx_i32m1(vprev, max_jump, vl);
            vint32m1_t vtmp = __riscv_vmax_vv_i32m1(v, vlow, vl);
            vint32m1_t vclamp = __riscv_vmin_vv_i32m1(vtmp, vhigh, vl);

            vbool32_t mchanged = __riscv_vmsne_vv_i32m1_b32(v, vclamp, vl);
            updates += (int)__riscv_vcpop_m_b32(mchanged, vl);
            v = vclamp;

            int next_base = base + stride;
            if (next_base < n) {
                int remain_next = n - next_base;
                int lane_next = remain_next < lanes ? remain_next : lanes;
                size_t vl_next = __riscv_vsetvl_e32m1((size_t)lane_next);

                vint32m1_t vfloor = __riscv_vsub_vx_i32m1(v, max_jump, vl);
                vint32m1_t vnext = __riscv_vle32_v_i32m1((const int32_t *)(data + next_base), vl_next);
                vbool32_t mupd = __riscv_vmslt_vv_i32m1_b32(vnext, vfloor, vl_next);
                __riscv_vse32_v_i32m1_m(mupd, (int32_t *)(data + next_base), vfloor, vl_next);
                updates += (int)__riscv_vcpop_m_b32(mupd, vl_next);
            }

            __riscv_vse32_v_i32m1((int32_t *)(data + base), v, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(v, 0, vl), vl);
            vprev = v;
        }

        int32_t prev_lane[lanes];
        __riscv_vse32_v_i32m1((int32_t *)prev_lane, vprev, vl);

        long long tail_sum = 0;
        for (int base = end_base + stride; base < n; base += stride) {
            int lane_count = n - base;
            if (lane_count > lanes) {
                lane_count = lanes;
            }

            for (int l = 0; l < lane_count; ++l) {
                int idx = base + l;
                int v = data[idx];

                int high = prev_lane[l] + max_jump;
                int low = prev_lane[l] - max_jump;
                if (v > high) {
                    v = high;
                    ++updates;
                } else if (v < low) {
                    v = low;
                    ++updates;
                }

                int next_idx = idx + stride;
                int next_floor = v - max_jump;
                if (next_idx < n && data[next_idx] < next_floor) {
                    data[next_idx] = next_floor;
                    ++updates;
                }

                data[idx] = v;
                prev_lane[l] = v;
                tail_sum += (long long)v;
            }
        }

        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vacc, vl);
        int64_t partial = 0;
        __riscv_vse64_v_i64m1(&partial, vred, 1);

        total += (long long)partial + tail_sum;
        off_block += lanes;
    }

    *sum_out = total;
    return updates;
}

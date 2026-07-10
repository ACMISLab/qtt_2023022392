/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5479
 * Dataset record id: teacher::codenet_d9e3b64b44bd4370_variant_a::grounded_direct_v1
 * sample_id: codenet_d9e3b64b44bd4370_variant_a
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
int count_strided_k_sum_paths(const int *data, int logical_n, int stride, int choose_k, int target,
                              int *q_sum, int *q_last, int *q_depth, int max_states,
                              int *depth_hits, int depth_hits_len) {
    int i;
    int head = 0;
    int tail = 0;
    int hits = 0;

    if (data == 0 || q_sum == 0 || q_last == 0 || q_depth == 0 || depth_hits == 0) {
        return -1;
    }
    if (logical_n < 0 || stride <= 0 || choose_k < 0 || choose_k > logical_n || max_states <= 0 || depth_hits_len < 0) {
        return -1;
    }

    i = 0;
    while (i < depth_hits_len) {
        depth_hits[i] = 0;
        i++;
    }

    q_sum[0] = 0;
    q_last[0] = -1;
    q_depth[0] = 0;
    tail = 1;

    while (head < tail) {
        int cur_sum = q_sum[head];
        int cur_last = q_last[head];
        int cur_depth = q_depth[head];
        head++;

        if (cur_depth == choose_k) {
            if (cur_sum == target) {
                hits++;
                if (cur_depth < depth_hits_len) {
                    depth_hits[cur_depth] += 1;
                }
            }
            continue;
        }

        i = cur_last + 1;
        while (i < logical_n) {
            int next_depth = cur_depth + 1;
            int next_sum = cur_sum + data[i * stride];

            if (tail >= max_states) {
                return -2;
            }

            q_sum[tail] = next_sum;
            q_last[tail] = i;
            q_depth[tail] = next_depth;
            tail++;

            if (next_depth < depth_hits_len && next_sum <= target) {
                depth_hits[next_depth] += 1;
            }

            i++;
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_k_sum_paths(const int *data, int logical_n, int stride, int choose_k, int target, int *q_sum, int *q_last, int *q_depth, int max_states, int *depth_hits, int depth_hits_len)
{
    int i;
    int head = 0;
    int tail = 0;
    int hits = 0;
    ptrdiff_t byte_stride;

    if (data == 0 || q_sum == 0 || q_last == 0 || q_depth == 0 || depth_hits == 0) {
        return -1;
    }
    if (logical_n < 0 || stride <= 0 || choose_k < 0 || choose_k > logical_n || max_states <= 0 || depth_hits_len < 0) {
        return -1;
    }

    i = 0;
    while (i < depth_hits_len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(depth_hits_len - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(depth_hits + i, vz, vl);
        i += (int)vl;
    }

    q_sum[0] = 0;
    q_last[0] = -1;
    q_depth[0] = 0;
    tail = 1;
    byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (head < tail) {
        int cur_sum = q_sum[head];
        int cur_last = q_last[head];
        int cur_depth = q_depth[head];
        head++;

        if (cur_depth == choose_k) {
            if (cur_sum == target) {
                hits++;
                if (cur_depth < depth_hits_len) {
                    depth_hits[cur_depth] += 1;
                }
            }
            continue;
        }

        int next_depth = cur_depth + 1;
        const int track_hits = (next_depth < depth_hits_len);
        size_t vlmax = 0;
        vint32m1_t vcount;

        if (track_hits) {
            vlmax = __riscv_vsetvl_e32m1((size_t)logical_n);
            vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
        }

        i = cur_last + 1;
        while (i < logical_n) {
            int remaining = logical_n - i;
            int slots_left = max_states - tail;

            if (slots_left <= 0) {
                if (track_hits) {
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
                    int32_t add = 0;
                    __riscv_vse32_v_i32m1(&add, vred, 1);
                    depth_hits[next_depth] += (int)add;
                }
                return -2;
            }

            int take = (remaining < slots_left) ? remaining : slots_left;
            size_t vl = __riscv_vsetvl_e32m1((size_t)take);

            const int *base = data + (ptrdiff_t)i * (ptrdiff_t)stride;
            vint32m1_t vdata = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vint32m1_t vnext = __riscv_vadd_vx_i32m1(vdata, cur_sum, vl);

            __riscv_vse32_v_i32m1(q_sum + tail, vnext, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            __riscv_vse32_v_u32m1((uint32_t *)(q_last + tail), vidx, vl);

            vint32m1_t vdepth = __riscv_vmv_v_x_i32m1(next_depth, vl);
            __riscv_vse32_v_i32m1(q_depth + tail, vdepth, vl);

            if (track_hits) {
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vnext, target, vl);
                vcount = __riscv_vadd_vx_i32m1_m(m_le, vcount, 1, vl);
            }

            tail += (int)vl;
            i += (int)vl;
        }

        if (track_hits) {
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
            int32_t add = 0;
            __riscv_vse32_v_i32m1(&add, vred, 1);
            depth_hits[next_depth] += (int)add;
        }
    }

    return hits;
}

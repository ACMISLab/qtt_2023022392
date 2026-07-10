/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3182
 * Dataset record id: teacher::codenet_78a8a36c59ec80e5_variant_a::grounded_direct_v1
 * sample_id: codenet_78a8a36c59ec80e5_variant_a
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
int accumulate_stride_waves(const int *step_limit,
                           const int *weights,
                           int n,
                           int start,
                           int stride,
                           int max_waves,
                           int *visited,
                           int *frontier_buf,
                           int *scratch_buf,
                           int *best_score) {
    if (!step_limit || !weights || !visited || !frontier_buf || !scratch_buf || !best_score) return 0;
    if (n <= 0 || start < 0 || start >= n || stride <= 0 || max_waves <= 0) return 0;

    for (int i = 0; i < n; ++i) {
        visited[i] = 0;
        best_score[i] = -2147483647 - 1;
    }

    int *frontier = frontier_buf;
    int *next_frontier = scratch_buf;
    int frontier_len = 1;
    int wave = 0;

    frontier[0] = start;
    visited[start] = 1;
    best_score[start] = weights[start];

    int total_gain = weights[start];
    int peak_score = best_score[start];

    while (frontier_len > 0 && wave < max_waves) {
        int next_len = 0;
        int wave_gain = 0;

        for (int i = 0; i < frontier_len; ++i) {
            int cell = frontier[i];
            int reach = cell + step_limit[cell];
            if (reach >= n) reach = n - 1;

            int base_score = best_score[cell];
            for (int pos = cell + stride; pos <= reach; pos += stride) {
                int candidate = base_score + weights[pos];

                if (visited[pos] == 0) {
                    visited[pos] = 1;
                    next_frontier[next_len++] = pos;
                    best_score[pos] = candidate;
                    wave_gain += weights[pos];
                    if (candidate > peak_score) peak_score = candidate;
                } else if (candidate > best_score[pos]) {
                    best_score[pos] = candidate;
                    if (candidate > peak_score) peak_score = candidate;
                }
            }
        }

        total_gain += wave_gain;

        int *tmp = frontier;
        frontier = next_frontier;
        next_frontier = tmp;
        frontier_len = next_len;
        ++wave;
    }

    return peak_score + total_gain;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_stride_waves(const int *step_limit, const int *weights, int n, int start, int stride, int max_waves, int *visited, int *frontier_buf, int *scratch_buf, int *best_score)
{
    if (!step_limit || !weights || !visited || !frontier_buf || !scratch_buf || !best_score) return 0;
    if (n <= 0 || start < 0 || start >= n || stride <= 0 || max_waves <= 0) return 0;

    int init_i = 0;
    while (init_i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - init_i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vmin = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vl);
        __riscv_vse32_v_i32m1(visited + init_i, vzero, vl);
        __riscv_vse32_v_i32m1(best_score + init_i, vmin, vl);
        init_i += (int)vl;
    }

    int *frontier = frontier_buf;
    int *next_frontier = scratch_buf;
    int frontier_len = 1;
    int wave = 0;

    frontier[0] = start;
    visited[start] = 1;
    best_score[start] = weights[start];

    int total_gain = weights[start];
    int peak_score = best_score[start];

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (frontier_len > 0 && wave < max_waves) {
        int next_len = 0;
        int wave_gain = 0;

        for (int i = 0; i < frontier_len; ++i) {
            int cell = frontier[i];
            int reach = cell + step_limit[cell];
            if (reach >= n) reach = n - 1;

            int base_score = best_score[cell];
            int first_pos = cell + stride;
            if (first_pos > reach) continue;

            int count = (reach - first_pos) / stride + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            const int vec_count = (count / (int)vl) * (int)vl;
            if (vec_count > 0) {
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vwg = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vmax = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

                for (int idx = 0; idx < vec_count; idx += (int)vl) {
                    int base_pos = first_pos + idx * stride;

                    vint32m1_t vweights = __riscv_vlse32_v_i32m1((const int32_t *)(weights + base_pos), byte_stride, vl);
                    vint32m1_t vvis = __riscv_vlse32_v_i32m1((const int32_t *)(visited + base_pos), byte_stride, vl);
                    vint32m1_t vbest = __riscv_vlse32_v_i32m1((const int32_t *)(best_score + base_pos), byte_stride, vl);

                    vint32m1_t vcand = __riscv_vadd_vx_i32m1(vweights, base_score, vl);
                    vint32m1_t vnewbest = __riscv_vmax_vv_i32m1(vbest, vcand, vl);

                    __riscv_vsse32_v_i32m1((int32_t *)(best_score + base_pos), byte_stride, vnewbest, vl);
                    __riscv_vsse32_v_i32m1((int32_t *)(visited + base_pos), byte_stride, vone, vl);

                    vmax = __riscv_vmax_vv_i32m1(vmax, vnewbest, vl);

                    vbool32_t m_new = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
                    vwg = __riscv_vadd_vv_i32m1_m(m_new, vwg, vweights, vl);

                    vuint32m1_t voff = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
                    vuint32m1_t vpos = __riscv_vadd_vx_u32m1(voff, (uint32_t)base_pos, vl);
                    vuint32m1_t vpos_packed = __riscv_vcompress_vm_u32m1(vpos, m_new, vl);
                    size_t newcnt = __riscv_vcpop_m_b32(m_new, vl);
                    if (newcnt != 0) {
                        __riscv_vse32_v_u32m1((uint32_t *)(next_frontier + next_len), vpos_packed, newcnt);
                        next_len += (int)newcnt;
                    }
                }

                vint32m1_t redwg = __riscv_vredsum_vs_i32m1_i32m1(vwg, vzero, vl);
                int32_t tmpwg = 0;
                __riscv_vse32_v_i32m1(&tmpwg, redwg, 1);
                wave_gain += (int)tmpwg;

                vint32m1_t vmin = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vl);
                vint32m1_t redmax = __riscv_vredmax_vs_i32m1_i32m1(vmax, vmin, vl);
                int32_t tmpmax = (-2147483647 - 1);
                __riscv_vse32_v_i32m1(&tmpmax, redmax, 1);
                if ((int)tmpmax > peak_score) peak_score = (int)tmpmax;
            }

            for (int t = vec_count; t < count; ++t) {
                int pos = first_pos + t * stride;
                int w = weights[pos];
                int candidate = base_score + w;
                if (candidate > best_score[pos]) {
                    best_score[pos] = candidate;
                    if (candidate > peak_score) peak_score = candidate;
                }
                if (visited[pos] == 0) {
                    visited[pos] = 1;
                    next_frontier[next_len++] = pos;
                    wave_gain += w;
                }
            }
        }

        total_gain += wave_gain;

        int *tmp = frontier;
        frontier = next_frontier;
        next_frontier = tmp;
        frontier_len = next_len;
        ++wave;
    }

    return peak_score + total_gain;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5185
 * Dataset record id: teacher::codenet_cd5794bd2da7098a_variant_a::grounded_direct_v1
 * sample_id: codenet_cd5794bd2da7098a_variant_a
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
int wavefront_strided_reduce(
    const int *jump_len,
    const int *value,
    int n,
    int start,
    int stride,
    int max_steps,
    int *queue,
    int *next_queue,
    unsigned char *visited,
    long long *step_reduction
) {
    if (!jump_len || !value || !queue || !next_queue || !visited || !step_reduction) {
        return -1;
    }
    if (n <= 0 || start < 0 || start >= n || max_steps < 0) {
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; i++) {
        visited[i] = 0;
    }

    queue[0] = start;
    visited[start] = 1;

    int queue_len = 1;
    int reached = 1;
    int step = 0;

    while (queue_len > 0 && step < max_steps) {
        int next_len = 0;
        long long reduced_sum = 0;

        for (int i = 0; i < queue_len; i++) {
            int cell = queue[i];
            int jump = jump_len[cell];
            if (jump < 0) {
                jump = 0;
            }

            int limit = cell + jump;
            if (limit >= n) {
                limit = n - 1;
            }

            int first = cell + stride;
            if (first < cell + 1) {
                first = cell + 1;
            }

            for (int next = first; next <= limit; next += stride) {
                int score = *(value + next);

                if (visited[next] == 0) {
                    visited[next] = 1;
                    next_queue[next_len++] = next;
                    reached++;

                    if (score > 0) {
                        reduced_sum += score;
                    }
                } else if ((score & 1) == 0) {
                    reduced_sum += score / 2;
                }
            }
        }

        step_reduction[step] = reduced_sum;

        for (int i = 0; i < next_len; i++) {
            queue[i] = next_queue[i];
        }

        queue_len = next_len;
        step++;
    }

    return reached;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int wavefront_strided_reduce(const int *jump_len, const int *value, int n, int start, int stride, int max_steps, int *queue, int *next_queue, unsigned char *visited, long long *step_reduction)
{
    if (!jump_len || !value || !queue || !next_queue || !visited || !step_reduction) {
        return -1;
    }
    if (n <= 0 || start < 0 || start >= n || max_steps < 0) {
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    {
        uint8_t *vis8 = (uint8_t *)visited;
        size_t i = 0;
        const size_t un = (size_t)n;
        while (i < un) {
            const size_t vl = __riscv_vsetvl_e8m8(un - i);
            const vuint8m8_t vzero = __riscv_vmv_v_x_u8m8(0, vl);
            __riscv_vse8_v_u8m8(vis8 + i, vzero, vl);
            i += vl;
        }
    }

    queue[0] = start;
    visited[start] = 1;

    int queue_len = 1;
    int reached = 1;
    int step = 0;
    const ptrdiff_t value_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const ptrdiff_t visited_byte_stride = (ptrdiff_t)stride;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);

    while (queue_len > 0 && step < max_steps) {
        int next_len = 0;
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int i = 0; i < queue_len; ++i) {
            int cell = queue[i];
            int jump = jump_len[cell];
            if (jump < 0) {
                jump = 0;
            }

            int limit = cell + jump;
            if (limit >= n) {
                limit = n - 1;
            }

            int first = cell + stride;
            if (first < cell + 1) {
                first = cell + 1;
            }

            int next = first;
            while (next <= limit) {
                const int remaining = (limit - next) / stride + 1;
                const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                const int32_t *vbase = (const int32_t *)(value + next);
                const uint8_t *vvis_base = (const uint8_t *)(visited + next);
                const vint32m1_t vscore = __riscv_vlse32_v_i32m1(vbase, value_byte_stride, vl);
                const vuint8mf4_t vvis =
                    __riscv_vlse8_v_u8mf4(vvis_base, visited_byte_stride, vl);

                const vbool32_t m_new = __riscv_vmseq_vx_u8mf4_b32(vvis, 0, vl);
                const size_t n_new = __riscv_vcpop_m_b32(m_new, vl);
                if (n_new) {
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t v_idx = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
                    v_idx = __riscv_vadd_vx_u32m1(v_idx, (uint32_t)next, vl);

                    const vuint32m1_t v_packed = __riscv_vcompress_vm_u32m1(v_idx, m_new, vl);
                    const size_t vl_store = __riscv_vsetvl_e32m1(n_new);
                    __riscv_vse32_v_u32m1((uint32_t *)(next_queue + next_len), v_packed, vl_store);

                    next_len += (int)n_new;
                    reached += (int)n_new;
                }

                const vuint8m1_t vone8 = __riscv_vmv_v_x_u8m1(1, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(visited + next), visited_byte_stride, vone8, vl);

                vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vscore, 0, vl);
                m_pos = __riscv_vmand_mm_b32(m_new, m_pos, vl);

                const vint32m1_t vlsb = __riscv_vand_vx_i32m1(vscore, 1, vl);
                const vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
                const vbool32_t m_old = __riscv_vmnot_m_b32(m_new, vl);
                const vbool32_t m_old_even = __riscv_vmand_mm_b32(m_old, m_even, vl);

                vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vl);
                vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vscore, m_pos, vl);

                const vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vscore, 1, vl);
                vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vhalf, m_old_even, vl);

                const vint64m2_t vcontrib64 = __riscv_vwadd_vx_i64m2(vcontrib, 0, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib64, vl);

                next += (int)vl * stride;
            }
        }

        const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
        const vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
        step_reduction[step] = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

        for (int i = 0; i < next_len; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(next_len - i));
            const vint32m1_t vq = __riscv_vle32_v_i32m1((const int32_t *)(next_queue + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(queue + i), vq, vl);
            i += (int)vl;
        }

        queue_len = next_len;
        step++;
    }

    return reached;
}

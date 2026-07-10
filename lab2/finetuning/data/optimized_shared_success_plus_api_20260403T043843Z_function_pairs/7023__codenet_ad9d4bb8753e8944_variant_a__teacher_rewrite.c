/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7023
 * Dataset record id: teacher::codenet_ad9d4bb8753e8944_variant_a::grounded_direct_v1
 * sample_id: codenet_ad9d4bb8753e8944_variant_a
 * split: val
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
int build_epsilon_closure_scalar(const int *current_states,
                                 int current_count,
                                 const int *epsilon_offsets,
                                 const int *epsilon_targets,
                                 int state_count,
                                 int *next_states,
                                 int next_capacity,
                                 unsigned char *visited) {
    if (!current_states || !epsilon_offsets || !epsilon_targets || !next_states || !visited ||
        current_count < 0 || state_count <= 0 || next_capacity <= 0) {
        return 0;
    }

    for (int i = 0; i < state_count; ++i) {
        visited[i] = 0;
    }

    int write_count = 0;
    for (int i = current_count - 1; i >= 0; --i) {
        int s = current_states[i];
        if (s < 0 || s >= state_count || visited[s]) {
            continue;
        }
        visited[s] = 1;
        if (write_count >= next_capacity) {
            return write_count;
        }
        next_states[write_count++] = s;
    }

    int read_idx = 0;
    while (read_idx < write_count) {
        int s = next_states[read_idx++];
        int begin = epsilon_offsets[s];
        int end = epsilon_offsets[s + 1];
        if (begin < 0) {
            begin = 0;
        }
        if (end < begin) {
            end = begin;
        }

        const int *p = epsilon_targets + begin;
        for (int j = begin; j < end; ++j, ++p) {
            int t = *p;
            if (t < 0 || t >= state_count || visited[t]) {
                continue;
            }
            visited[t] = 1;
            if (write_count >= next_capacity) {
                return write_count;
            }
            next_states[write_count++] = t;
        }
    }

    return write_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_epsilon_closure_scalar(const int *current_states, int current_count, const int *epsilon_offsets, const int *epsilon_targets, int state_count, int *next_states, int next_capacity, unsigned char *visited)
{
    if (!current_states || !epsilon_offsets || !epsilon_targets || !next_states || !visited ||
        current_count < 0 || state_count <= 0 || next_capacity <= 0) {
        return 0;
    }

    for (int i = 0; i < state_count;) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(state_count - i));
        vuint8m8_t vzero = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
        __riscv_vse8_v_u8m8((uint8_t *)visited + i, vzero, vl);
        i += (int)vl;
    }

    int write_count = 0;
    for (int i = current_count - 1; i >= 0; --i) {
        int s = current_states[i];
        if (s < 0 || s >= state_count || visited[s]) {
            continue;
        }
        visited[s] = 1;
        if (write_count >= next_capacity) {
            return write_count;
        }
        next_states[write_count++] = s;
    }

    int read_idx = 0;
    while (read_idx < write_count) {
        if (write_count >= next_capacity) {
            return write_count;
        }

        int s = next_states[read_idx++];
        int begin = epsilon_offsets[s];
        int end = epsilon_offsets[s + 1];
        if (begin < 0) {
            begin = 0;
        }
        if (end < begin) {
            end = begin;
        }

        int j = begin;
        while (j < end) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(end - j));
            vint32m4_t vt = __riscv_vle32_v_i32m4((const int32_t *)(epsilon_targets + j), vl);

            vbool8_t ge0 = __riscv_vmsge_vx_i32m4_b8(vt, 0, vl);
            vbool8_t ltN = __riscv_vmslt_vx_i32m4_b8(vt, state_count, vl);
            vbool8_t in_range = __riscv_vmand_mm_b8(ge0, ltN, vl);

            unsigned long any_in_range = __riscv_vcpop_m_b8(in_range, vl);
            if (any_in_range) {
                vuint32m4_t idx = __riscv_vle32_v_u32m4((const uint32_t *)(epsilon_targets + j), vl);
                vuint8m1_t vvis = __riscv_vluxei32_v_u8m1_m(in_range, (const uint8_t *)visited, idx, vl);

                vbool8_t unvisited = __riscv_vmseq_vx_u8m1_b8(vvis, (uint8_t)0, vl);
                vbool8_t valid = __riscv_vmand_mm_b8(in_range, unvisited, vl);

                unsigned long kept = __riscv_vcpop_m_b8(valid, vl);
                if (kept) {
                    int remaining_capacity = next_capacity - write_count;
                    if ((int)kept > remaining_capacity) {
                        for (; j < end; ++j) {
                            int t = epsilon_targets[j];
                            if (t < 0 || t >= state_count || visited[t]) {
                                continue;
                            }
                            visited[t] = 1;
                            if (write_count >= next_capacity) {
                                return write_count;
                            }
                            next_states[write_count++] = t;
                        }
                        return write_count;
                    }

                    vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
                    __riscv_vsuxei32_v_u8m1_m(valid, (uint8_t *)visited, idx, vone, vl);

                    vint32m4_t packed = __riscv_vcompress_vm_i32m4(vt, valid, vl);
                    size_t out_vl = __riscv_vsetvl_e32m4((size_t)kept);
                    __riscv_vse32_v_i32m4((int32_t *)(next_states + write_count), packed, out_vl);
                    write_count += (int)kept;
                }
            }

            j += (int)vl;
        }
    }

    return write_count;
}

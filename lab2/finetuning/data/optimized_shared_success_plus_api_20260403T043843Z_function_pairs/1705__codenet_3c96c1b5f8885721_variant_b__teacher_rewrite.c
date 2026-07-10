/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1705
 * Dataset record id: teacher::codenet_3c96c1b5f8885721_variant_b::grounded_direct_v1
 * sample_id: codenet_3c96c1b5f8885721_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int advance_transition_matrix(
    int state_count,
    const int *active_states,
    int active_count,
    const unsigned char transition[state_count][state_count],
    const float edge_weight[state_count][state_count],
    const float *state_bias,
    unsigned char input_symbol,
    int *next_states,
    float *next_score,
    unsigned char *visited)
{
    int next_count = 0;

    for (int s = 0; s < state_count; ++s) {
        visited[s] = 0;
        next_score[s] = 0.0f;
    }

    for (int i = active_count - 1; i >= 0; --i) {
        int from = active_states[i];
        if (from < 0 || from >= state_count) {
            continue;
        }

        const unsigned char *tr_row = transition[from];
        const float *w_row = edge_weight[from];
        float base = state_bias[from];

        for (int to = 0; to < state_count; ++to) {
            if (tr_row[to] != input_symbol) {
                continue;
            }

            float contribution = w_row[to] + base;
            if (!visited[to]) {
                visited[to] = 1;
                next_states[next_count++] = to;
                next_score[to] = contribution;
            } else {
                next_score[to] += contribution;
            }
        }
    }

    return next_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int advance_transition_matrix(int state_count, const int *active_states, int active_count, const unsigned char transition[state_count][state_count], const float edge_weight[state_count][state_count], const float *state_bias, unsigned char input_symbol, int *next_states, float *next_score, unsigned char *visited)
{
    int next_count = 0;

    for (int s = 0; s < state_count;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(state_count - s));
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(visited + s, vzero, vl);
        s += (int)vl;
    }
    for (int s = 0; s < state_count;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(state_count - s));
        vfloat32m4_t vzero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        __riscv_vse32_v_f32m4(next_score + s, vzero, vl);
        s += (int)vl;
    }

    for (int i = active_count - 1; i >= 0; --i) {
        int from = active_states[i];
        if (from < 0 || from >= state_count) {
            continue;
        }

        const unsigned char *tr_row = transition[from];
        const float *w_row = edge_weight[from];
        float base = state_bias[from];

        for (int to = 0; to < state_count;) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(state_count - to));

            vuint8m1_t vtr = __riscv_vle8_v_u8m1(tr_row + to, vl);
            vbool8_t match = __riscv_vmseq_vx_u8m1_b8(vtr, (uint8_t)input_symbol, vl);
            unsigned long match_count = __riscv_vcpop_m_b8(match, vl);
            if (match_count == 0) {
                to += (int)vl;
                continue;
            }

            vuint8m1_t vvis = __riscv_vle8_v_u8m1(visited + to, vl);
            vbool8_t not_visited = __riscv_vmseq_vx_u8m1_b8(vvis, 0, vl);
            vbool8_t new_mask = __riscv_vmand_mm_b8(match, not_visited, vl);
            vbool8_t old_mask = __riscv_vmand_mm_b8(match, __riscv_vmnot_m_b8(not_visited, vl), vl);

            vfloat32m4_t vw = __riscv_vle32_v_f32m4(w_row + to, vl);
            vfloat32m4_t vcontrib = __riscv_vfadd_vf_f32m4(vw, base, vl);

            vfloat32m4_t vscore = __riscv_vle32_v_f32m4(next_score + to, vl);
            vfloat32m4_t vscore_add = __riscv_vfadd_vv_f32m4(vscore, vcontrib, vl);
            __riscv_vse32_v_f32m4_m(old_mask, next_score + to, vscore_add, vl);
            __riscv_vse32_v_f32m4_m(new_mask, next_score + to, vcontrib, vl);

            vuint8m1_t vones = __riscv_vmv_v_x_u8m1(1, vl);
            __riscv_vse8_v_u8m1_m(new_mask, visited + to, vones, vl);

            unsigned long new_count = __riscv_vcpop_m_b8(new_mask, vl);
            if (new_count != 0) {
                vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
                vuint32m4_t vcol = __riscv_vadd_vx_u32m4(vid, (unsigned int)to, vl);
                vuint32m4_t vcomp = __riscv_vcompress_vm_u32m4(vcol, new_mask, vl);
                size_t out_vl = __riscv_vsetvl_e32m4((size_t)new_count);
                __riscv_vse32_v_u32m4((unsigned int *)(next_states + next_count), vcomp, out_vl);
                next_count += (int)new_count;
            }

            to += (int)vl;
        }
    }

    return next_count;
}

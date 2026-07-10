/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1053
 * Dataset record id: teacher::codenet_2542cc184f4678dd_variant_a::grounded_direct_v1
 * sample_id: codenet_2542cc184f4678dd_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int select_reduce_strided(const int *matrix, int n, int stride, int max_rounds, int invalid_value,
                          int *score, int *active, int *picked, int *sum_out) {
    if (!matrix || !score || !active || !picked || n <= 0 || stride <= 0 || max_rounds <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    int cols = stride < n ? stride : n;
    int chosen_count = 0;
    int sum = 0;

    for (int round = 0; round < max_rounds; ++round) {
        int best_idx = -1;
        int best_val = invalid_value;

        for (int i = 0; i < n; ++i) {
            int s = score[i];
            if (active[i] && s != invalid_value && (best_idx < 0 || s < best_val)) {
                best_val = s;
                best_idx = i;
            }
        }

        if (best_idx < 0) {
            break;
        }

        active[best_idx] = 0;
        picked[chosen_count++] = best_idx;
        sum += best_val;

        int row_off = best_idx * stride;
        for (int j = 0; j < cols; ++j) {
            int w = matrix[row_off + j];
            if (!active[j] || w == invalid_value) {
                continue;
            }
            if (score[j] == invalid_value || w < score[j]) {
                score[j] = w;
            }
        }
    }

    if (sum_out) {
        *sum_out = sum;
    }
    return chosen_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_reduce_strided(const int *matrix, int n, int stride, int max_rounds, int invalid_value,
                          int *score, int *active, int *picked, int *sum_out)
{
    if (!matrix || !score || !active || !picked || n <= 0 || stride <= 0 || max_rounds <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    int cols = stride < n ? stride : n;
    int chosen_count = 0;
    int sum = 0;

    size_t vl_n = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid_n = __riscv_vid_v_u32m1(vl_n);
    vint32m1_t vmax_n = __riscv_vmv_v_x_i32m1((int)INT32_MAX, vl_n);

    for (int round = 0; round < max_rounds; ++round) {
        vint32m1_t vmin_acc = vmax_n;

        for (int i = 0; i < n; i += (int)vl_n) {
            int remaining = n - i;
            vbool32_t m_in = __riscv_vmsltu_vx_u32m1_b32(vid_n, (uint32_t)remaining, vl_n);
            vint32m1_t vscore = __riscv_vle32_v_i32m1_m(m_in, (const int32_t *)(score + i), vl_n);
            vint32m1_t vactive =
                __riscv_vle32_v_i32m1_m(m_in, (const int32_t *)(active + i), vl_n);

            vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vactive, 0, vl_n);
            vbool32_t m_valid_score = __riscv_vmsne_vx_i32m1_b32(vscore, invalid_value, vl_n);
            vbool32_t m_valid = __riscv_vmand_mm_b32(m_active, m_valid_score, vl_n);
            m_valid = __riscv_vmand_mm_b32(m_valid, m_in, vl_n);

            vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vmax_n, vscore, m_valid, vl_n);
            vmin_acc = __riscv_vmin_vv_i32m1(vmin_acc, vcand, vl_n);
        }

        vint32m1_t red = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, vmax_n, vl_n);
        int best_val = __riscv_vmv_x_s_i32m1_i32(red);

        int best_idx = -1;
        for (int i = 0; i < n; i += (int)vl_n) {
            int remaining = n - i;
            vbool32_t m_in = __riscv_vmsltu_vx_u32m1_b32(vid_n, (uint32_t)remaining, vl_n);
            vint32m1_t vscore = __riscv_vle32_v_i32m1_m(m_in, (const int32_t *)(score + i), vl_n);
            vint32m1_t vactive =
                __riscv_vle32_v_i32m1_m(m_in, (const int32_t *)(active + i), vl_n);

            vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vactive, 0, vl_n);
            vbool32_t m_valid_score = __riscv_vmsne_vx_i32m1_b32(vscore, invalid_value, vl_n);
            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vscore, best_val, vl_n);
            vbool32_t m_match = __riscv_vmand_mm_b32(m_active, m_valid_score, vl_n);
            m_match = __riscv_vmand_mm_b32(m_match, m_eq, vl_n);
            m_match = __riscv_vmand_mm_b32(m_match, m_in, vl_n);

            size_t nbytes = (vl_n + 7u) >> 3;
            uint8_t mbuf[nbytes];
            __riscv_vsm_v_b32(mbuf, m_match, vl_n);

            size_t lane = (size_t)-1;
            for (size_t bi = 0; bi < nbytes; ++bi) {
                uint8_t byte = mbuf[bi];
                if (byte) {
                    lane = (bi * 8u) + (size_t)__builtin_ctz((unsigned)byte);
                    break;
                }
            }
            if (lane != (size_t)-1 && lane < (size_t)remaining) {
                best_idx = i + (int)lane;
                break;
            }
        }

        if (best_idx < 0) {
            break;
        }

        active[best_idx] = 0;
        picked[chosen_count++] = best_idx;
        sum += best_val;

        int row_off = best_idx * stride;
        for (int j = 0; j < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vmat = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_off + j), vl);
            vint32m1_t vactive = __riscv_vle32_v_i32m1((const int32_t *)(active + j), vl);
            vint32m1_t vscore = __riscv_vle32_v_i32m1((const int32_t *)(score + j), vl);

            vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vactive, 0, vl);
            vbool32_t m_w_valid = __riscv_vmsne_vx_i32m1_b32(vmat, invalid_value, vl);
            vbool32_t m_do = __riscv_vmand_mm_b32(m_active, m_w_valid, vl);

            vbool32_t m_score_inv = __riscv_vmseq_vx_i32m1_b32(vscore, invalid_value, vl);
            vbool32_t m_replace = __riscv_vmand_mm_b32(m_do, m_score_inv, vl);

            vint32m1_t vscore_rep = __riscv_vmerge_vvm_i32m1(vscore, vmat, m_replace, vl);
            vint32m1_t vmin = __riscv_vmin_vv_i32m1(vscore_rep, vmat, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vscore, vmin, m_do, vl);

            __riscv_vse32_v_i32m1((int32_t *)(score + j), vout, vl);
            j += (int)vl;
        }
    }

    if (sum_out) {
        *sum_out = sum;
    }
    return chosen_count;
}

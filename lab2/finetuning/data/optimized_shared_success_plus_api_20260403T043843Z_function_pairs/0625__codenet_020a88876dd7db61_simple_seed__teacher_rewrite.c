/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0625
 * Dataset record id: teacher::codenet_020a88876dd7db61_simple_seed::grounded_direct_v1
 * sample_id: codenet_020a88876dd7db61_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void find_min_equal_pair_21(const int *restrict A,
                            int *restrict out_ans_i,
                            int *restrict out_ans_j,
                            int *restrict out_ans_ai,
                            int *restrict out_ans_i_j) {
    int ans_i = 2147483647;
    int ans_j = -1;
    int ans_ai = 0;
    int ans_i_j = -1;

    for (int j = 0; j <= 20; ++j) {
        int aj = A[j];
        for (int i = j + 1; i <= 20; ++i) {
            int ai = A[i];
            int take = (ai == aj) && (ans_i > i);
            ans_i = take ? i : ans_i;
            ans_j = take ? j : ans_j;
            ans_ai = take ? ai : ans_ai;
            ans_i_j = take ? (i - j) : ans_i_j;
        }
    }

    *out_ans_i = ans_i;
    *out_ans_j = ans_j;
    *out_ans_ai = ans_ai;
    *out_ans_i_j = ans_i_j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void find_min_equal_pair_21(const int *restrict A, int *restrict out_ans_i, int *restrict out_ans_j, int *restrict out_ans_ai, int *restrict out_ans_i_j)
{
    int ans_i = 2147483647;
    int ans_j = -1;
    int ans_ai = 0;
    int ans_i_j = -1;

    for (int i = 1; i <= 20; ++i) {
        int32_t ai = (int32_t)A[i];
        int found_j = -1;

        int j = 0;
        while (j < i) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)(i - j));
            vint32m2_t vj = __riscv_vle32_v_i32m2((const int32_t *)(A + j), vl);
            vbool16_t m = __riscv_vmseq_vx_i32m2_b16(vj, ai, vl);
            long pos = __riscv_vfirst_m_b16(m, vl);
            if (pos >= 0) {
                found_j = j + (int)pos;
                break;
            }
            j += (int)vl;
        }

        if (found_j >= 0) {
            ans_i = i;
            ans_j = found_j;
            ans_ai = (int)ai;
            ans_i_j = i - found_j;
            break;
        }
    }

    *out_ans_i = ans_i;
    *out_ans_j = ans_j;
    *out_ans_ai = ans_ai;
    *out_ans_i_j = ans_i_j;
}

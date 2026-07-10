/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2327
 * Dataset record id: teacher::codenet_548e6680a448be12_variant_b::grounded_direct_v1
 * sample_id: codenet_548e6680a448be12_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
void score_digit_matrices(int rows, int cols, const int target[rows][cols], const int guess[rows][cols], int *hits, int *misplaced)
{
    int freq_target[10];
    int freq_guess[10];
    int i, r, c;

    if (hits == 0 || misplaced == 0) {
        return;
    }

    for (i = 0; i < 10; ++i) {
        freq_target[i] = 0;
        freq_guess[i] = 0;
    }
    *hits = 0;
    *misplaced = 0;

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int a = target[r][c];
            int b = guess[r][c];

            if (a == b) {
                ++(*hits);
            } else {
                if (a >= 0 && a < 10) {
                    ++freq_target[a];
                }
                if (b >= 0 && b < 10) {
                    ++freq_guess[b];
                }
            }
        }
    }

    for (i = 0; i < 10; ++i) {
        *misplaced += (freq_target[i] < freq_guess[i]) ? freq_target[i] : freq_guess[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void score_digit_matrices(int rows, int cols, const int target[rows][cols], const int guess[rows][cols], int *hits, int *misplaced)
{
    int freq_target[10];
    int freq_guess[10];
    int i, r;

    if (hits == 0 || misplaced == 0) {
        return;
    }

    for (i = 0; i < 10; ++i) {
        freq_target[i] = 0;
        freq_guess[i] = 0;
    }

    *hits = 0;
    *misplaced = 0;

    for (r = 0; r < rows; ++r) {
        const int *trow = target[r];
        const int *grow = guess[r];
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vt = __riscv_vle32_v_i32m1(trow + c, vl);
            vint32m1_t vg = __riscv_vle32_v_i32m1(grow + c, vl);

            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(vt, vg, vl);
            *hits += (int)__riscv_vcpop_m_b32(meq, vl);

            vbool32_t mmis = __riscv_vmnot_m_b32(meq, vl);
            for (int d = 0; d < 10; ++d) {
                vbool32_t mt = __riscv_vmseq_vx_i32m1_b32(vt, d, vl);
                vbool32_t mg = __riscv_vmseq_vx_i32m1_b32(vg, d, vl);
                freq_target[d] += (int)__riscv_vcpop_m_b32(__riscv_vmand_mm_b32(mmis, mt, vl), vl);
                freq_guess[d] += (int)__riscv_vcpop_m_b32(__riscv_vmand_mm_b32(mmis, mg, vl), vl);
            }

            c += (int)vl;
        }
    }

    for (i = 0; i < 10; ++i) {
        *misplaced += (freq_target[i] < freq_guess[i]) ? freq_target[i] : freq_guess[i];
    }
}

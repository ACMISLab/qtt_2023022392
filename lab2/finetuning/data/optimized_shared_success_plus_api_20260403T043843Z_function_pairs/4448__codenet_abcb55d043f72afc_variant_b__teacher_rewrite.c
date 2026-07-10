/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4448
 * Dataset record id: teacher::codenet_abcb55d043f72afc_variant_b::grounded_direct_v1
 * sample_id: codenet_abcb55d043f72afc_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void reorder_matrix_rows_by_local_variation(int *mat, int rows, int cols)
{
    if (mat == 0 || rows <= 1 || cols <= 0) {
        return;
    }

    int i = 1;
    while (i < rows) {
        int j = i - 1;
        while (j >= 0) {
            int left_base = j * cols;
            int right_base = (j + 1) * cols;

            int c = 0;
            int left_score = 0;
            int right_score = 0;
            while (c < cols) {
                int left = mat[left_base + c];
                int right = mat[right_base + c];

                int left_prev = (c > 0) ? mat[left_base + c - 1] : left;
                int right_prev = (c > 0) ? mat[right_base + c - 1] : right;

                int d_left = left - left_prev;
                int d_right = right - right_prev;

                left_score += (d_left < 0) ? -d_left : d_left;
                right_score += (d_right < 0) ? -d_right : d_right;
                c++;
            }

            if (left_score <= right_score) {
                break;
            }

            c = 0;
            while (c < cols) {
                int t = mat[left_base + c];
                mat[left_base + c] = mat[right_base + c];
                mat[right_base + c] = t;
                c++;
            }
            j--;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_matrix_rows_by_local_variation(int *mat, int rows, int cols)
{
    if (mat == 0 || rows <= 1 || cols <= 0) {
        return;
    }

    int scores[rows];

    for (int r = 0; r < rows; r++) {
        int *row = mat + r * cols;
        int score = 0;

        if (cols > 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1));
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vacc = vzero;

            for (int c = 1; c < cols; c += (int)vl) {
                size_t remaining = (size_t)(cols - c);
                vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

                vint32m1_t vcur = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row + c), vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row + c - 1), vl);

                vcur = __riscv_vmerge_vvm_i32m1(vzero, vcur, m, vl);
                vprev = __riscv_vmerge_vvm_i32m1(vzero, vprev, m, vl);

                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

                vacc = __riscv_vadd_vv_i32m1(vacc, vabs, vl);
            }

            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
            score = (int)__riscv_vmv_x_s_i32m1_i32(vsum);
        }

        scores[r] = score;
    }

    for (int i = 1; i < rows; i++) {
        int j = i - 1;
        while (j >= 0 && scores[j] > scores[j + 1]) {
            int left_base = j * cols;
            int right_base = (j + 1) * cols;

            int c = 0;
            while (c < cols) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
                vint32m1_t vleft = __riscv_vle32_v_i32m1(mat + left_base + c, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(mat + right_base + c, vl);
                __riscv_vse32_v_i32m1(mat + left_base + c, vright, vl);
                __riscv_vse32_v_i32m1(mat + right_base + c, vleft, vl);
                c += (int)vl;
            }

            int ts = scores[j];
            scores[j] = scores[j + 1];
            scores[j + 1] = ts;
            j--;
        }
    }
}

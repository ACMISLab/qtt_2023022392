/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3904
 * Dataset record id: teacher::codenet_953d43228e2e1ebc_variant_b::grounded_direct_v1
 * sample_id: codenet_953d43228e2e1ebc_variant_b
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
void reorder_rows_by_neighbor_sum(int *matrix, int rows, int cols) {
    if (rows <= 1 || cols <= 0) {
        return;
    }

    int score[rows];

    for (int r = 0; r < rows; ++r) {
        int accum = 0;
        int *row = matrix + r * cols;

        for (int c = 0; c < cols; ++c) {
            int center = row[c];
            int left = (c > 0) ? row[c - 1] : center;
            int right = (c + 1 < cols) ? row[c + 1] : center;
            int up = (r > 0) ? matrix[(r - 1) * cols + c] : center;
            int down = (r + 1 < rows) ? matrix[(r + 1) * cols + c] : center;

            int lap = center * 4 - left - right - up - down;
            accum += (lap >= 0) ? lap : -lap;
        }

        score[r] = accum;
    }

    for (int i = rows - 1; i > 0; --i) {
        for (int j = 0; j < i; ++j) {
            if (score[j] < score[j + 1]) {
                int tmp_score = score[j];
                score[j] = score[j + 1];
                score[j + 1] = tmp_score;

                int *a = matrix + j * cols;
                int *b = matrix + (j + 1) * cols;
                for (int c = 0; c < cols; ++c) {
                    int tmp = a[c];
                    a[c] = b[c];
                    b[c] = tmp;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_rows_by_neighbor_sum(int *matrix, int rows, int cols) {
    if (rows <= 1 || cols <= 0) {
        return;
    }

    int score[rows];

    for (int r = 0; r < rows; ++r) {
        int accum = 0;
        int *row = matrix + r * cols;
        int *row_up = (r > 0) ? (matrix + (r - 1) * cols) : row;
        int *row_down = (r + 1 < rows) ? (matrix + (r + 1) * cols) : row;

        if (cols == 1) {
            int center = row[0];
            int left = center;
            int right = center;
            int up = row_up[0];
            int down = row_down[0];
            int lap = center * 4 - left - right - up - down;
            accum += (lap >= 0) ? lap : -lap;
            score[r] = accum;
            continue;
        }

        {
            int center = row[0];
            int left = center;
            int right = row[1];
            int up = row_up[0];
            int down = row_down[0];
            int lap = center * 4 - left - right - up - down;
            accum += (lap >= 0) ? lap : -lap;
        }

        if (cols > 2) {
            const int interior = cols - 2;
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior);
            const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int idx = 0; idx < interior; idx += (int)vlmax) {
                const int rem = interior - idx;
                const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

                vint32m1_t v_center = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row + 1 + idx), vlmax);
                vint32m1_t v_left = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row + idx), vlmax);
                vint32m1_t v_right = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row + 2 + idx), vlmax);
                vint32m1_t v_up = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_up + 1 + idx), vlmax);
                vint32m1_t v_down = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_down + 1 + idx), vlmax);

                vint32m1_t v_lap = __riscv_vmul_vx_i32m1(v_center, 4, vlmax);
                v_lap = __riscv_vsub_vv_i32m1(v_lap, v_left, vlmax);
                v_lap = __riscv_vsub_vv_i32m1(v_lap, v_right, vlmax);
                v_lap = __riscv_vsub_vv_i32m1(v_lap, v_up, vlmax);
                v_lap = __riscv_vsub_vv_i32m1(v_lap, v_down, vlmax);

                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v_lap, 0, vlmax);
                vuint32m1_t ulap = __riscv_vreinterpret_v_i32m1_u32m1(v_lap);
                vuint32m1_t ulap_neg = __riscv_vrsub_vx_u32m1(ulap, 0, vlmax);
                vuint32m1_t uabs = __riscv_vmerge_vvm_u32m1(ulap, ulap_neg, m_neg, vlmax);
                vint32m1_t vabs = __riscv_vreinterpret_v_u32m1_i32m1(uabs);

                vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vabs, vlmax);
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
            accum += __riscv_vmv_x_s_i32m1_i32(vred);
        }

        {
            int c = cols - 1;
            int center = row[c];
            int left = row[c - 1];
            int right = center;
            int up = row_up[c];
            int down = row_down[c];
            int lap = center * 4 - left - right - up - down;
            accum += (lap >= 0) ? lap : -lap;
        }

        score[r] = accum;
    }

    for (int i = rows - 1; i > 0; --i) {
        for (int j = 0; j < i; ++j) {
            if (score[j] < score[j + 1]) {
                int tmp_score = score[j];
                score[j] = score[j + 1];
                score[j + 1] = tmp_score;

                int *a = matrix + j * cols;
                int *b = matrix + (j + 1) * cols;

                int c = 0;
                while (c < cols) {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
                    vint32m1_t va = __riscv_vle32_v_i32m1(a + c, vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1(b + c, vl);
                    __riscv_vse32_v_i32m1(a + c, vb, vl);
                    __riscv_vse32_v_i32m1(b + c, va, vl);
                    c += (int)vl;
                }
            }
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0406
 * Dataset record id: teacher::codenet_0880b57c3530e4cf_variant_b::grounded_direct_v1
 * sample_id: codenet_0880b57c3530e4cf_variant_b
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
int locate_key_with_max_neighborhood(int rows, int cols, int mat[rows][cols], int key, int *out_r, int *out_c) {
    if (rows <= 0 || cols <= 0 || out_r == 0 || out_c == 0) {
        return 0;
    }

    int found = 0;
    int best_sum = 0;

    for (int r = 0; r < rows; ++r) {
        int saved = mat[r][cols - 1];
        mat[r][cols - 1] = key;

        int c = 0;
        while (mat[r][c] != key) {
            c++;
        }

        mat[r][cols - 1] = saved;

        if (c < cols - 1 || saved == key) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int sum = 0;
            int rr = r0;
            while (rr <= r1) {
                int cc = c0;
                while (cc <= c1) {
                    sum += mat[rr][cc];
                    cc++;
                }
                rr++;
            }

            if (!found || sum > best_sum) {
                best_sum = sum;
                *out_r = r;
                *out_c = c;
                found = 1;
            }
        }
    }

    return found ? best_sum : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_key_with_max_neighborhood(int rows, int cols, int mat[rows][cols], int key, int *out_r, int *out_c)
{
    if (rows <= 0 || cols <= 0 || out_r == 0 || out_c == 0) {
        return 0;
    }

    int found = 0;
    int best_sum = 0;

    for (int r = 0; r < rows; ++r) {
        int *row = mat[r];
        int saved = row[cols - 1];
        row[cols - 1] = key;

        int c = 0;
        for (;;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(row + c, vl);
            vbool32_t mkey = __riscv_vmseq_vx_i32m1_b32(v, key, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t big = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vl);
            vuint32m1_t idx_or_big = __riscv_vmerge_vvm_u32m1(big, vid, mkey, vl);
            vuint32m1_t init_min = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vl);
            vuint32m1_t rmin = __riscv_vredminu_vs_u32m1_u32m1(idx_or_big, init_min, vl);
            uint32_t hit_u = __riscv_vmv_x_s_u32m1_u32(rmin);
            if (hit_u != 0xFFFFFFFFu) {
                c += (int)hit_u;
                break;
            }
            c += (int)vl;
        }

        row[cols - 1] = saved;

        if (c < cols - 1 || saved == key) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += mat[rr][cc];
                }
            }

            if (!found || sum > best_sum) {
                best_sum = sum;
                *out_r = r;
                *out_c = c;
                found = 1;
            }
        }
    }

    return found ? best_sum : 0;
}

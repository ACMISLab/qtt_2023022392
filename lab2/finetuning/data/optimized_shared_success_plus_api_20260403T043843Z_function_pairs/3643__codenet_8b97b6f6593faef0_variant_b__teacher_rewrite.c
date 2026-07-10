/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3643
 * Dataset record id: teacher::codenet_8b97b6f6593faef0_variant_b::grounded_direct_v1
 * sample_id: codenet_8b97b6f6593faef0_variant_b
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
void accumulate_neighbor_pairs(const char *grid, int rows, int cols, int pair_count[26][26]) {
    int i, j, r, c;

    for (i = 0; i < 26; ++i) {
        for (j = 0; j < 26; ++j) {
            pair_count[i][j] = 0;
        }
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (c = 0; c < cols; ++c) {
            int idx = row_base + c;
            char center = grid[idx];

            if (center < 'a' || center > 'z') {
                continue;
            }

            int a = center - 'a';

            if (c + 1 < cols) {
                char right = grid[idx + 1];
                if (right >= 'a' && right <= 'z') {
                    pair_count[a][right - 'a']++;
                }
            }

            if (r + 1 < rows) {
                char down = grid[idx + cols];
                if (down >= 'a' && down <= 'z') {
                    pair_count[a][down - 'a']++;
                }
            }

            if (c > 0) {
                char left = grid[idx - 1];
                if (left >= 'a' && left <= 'z') {
                    pair_count[a][left - 'a']++;
                }
            }

            if (r > 0) {
                char up = grid[idx - cols];
                if (up >= 'a' && up <= 'z') {
                    pair_count[a][up - 'a']++;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_neighbor_pairs(const char *grid, int rows, int cols, int pair_count[26][26])
{
    int32_t *dst = (int32_t *)&pair_count[0][0];
    for (int off = 0; off < 26 * 26; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)((26 * 26) - off));
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dst + off, z, vl);
        off += (int)vl;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            char center = grid[idx];

            if (center < 'a' || center > 'z') {
                continue;
            }

            int a = center - 'a';
            int b_vals[4];
            int nb = 0;

            if (c + 1 < cols) {
                char right = grid[idx + 1];
                if (right >= 'a' && right <= 'z') {
                    b_vals[nb++] = (int)(right - 'a');
                }
            }
            if (r + 1 < rows) {
                char down = grid[idx + cols];
                if (down >= 'a' && down <= 'z') {
                    b_vals[nb++] = (int)(down - 'a');
                }
            }
            if (c > 0) {
                char left = grid[idx - 1];
                if (left >= 'a' && left <= 'z') {
                    b_vals[nb++] = (int)(left - 'a');
                }
            }
            if (r > 0) {
                char up = grid[idx - cols];
                if (up >= 'a' && up <= 'z') {
                    b_vals[nb++] = (int)(up - 'a');
                }
            }

            if (!nb) {
                continue;
            }

            int32_t *row_ptr = (int32_t *)&pair_count[a][0];
            for (int off = 0; off < 26; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(26 - off));
                int seg_end = off + (int)vl;
                int seg_has = 0;
                for (int t = 0; t < nb; ++t) {
                    int b = b_vals[t];
                    if (b >= off && b < seg_end) {
                        seg_has = 1;
                        break;
                    }
                }
                if (!seg_has) {
                    off = seg_end;
                    continue;
                }

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)off, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vinc = vzero;
                for (int t = 0; t < nb; ++t) {
                    vbool32_t mb = __riscv_vmseq_vx_u32m1_b32(vidx, (uint32_t)b_vals[t], vl);
                    vinc = __riscv_vadd_vv_i32m1(vinc, __riscv_vmerge_vxm_i32m1(vzero, 1, mb, vl), vl);
                }

                vint32m1_t vrow = __riscv_vle32_v_i32m1(row_ptr + off, vl);
                vrow = __riscv_vadd_vv_i32m1(vrow, vinc, vl);
                __riscv_vse32_v_i32m1(row_ptr + off, vrow, vl);

                off = seg_end;
            }
        }
    }
}

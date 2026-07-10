/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4391
 * Dataset record id: teacher::codenet_a98fc3027d71c74d_variant_b::grounded_direct_v1
 * sample_id: codenet_a98fc3027d71c74d_variant_b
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
void tiled_neighborhood_blend(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int br, bc, r, c, rr, cc;

    for (br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;
                    int sum = 0;
                    int count = 0;

                    for (rr = r0; rr <= r1; ++rr) {
                        for (cc = c0; cc <= c1; ++cc) {
                            sum += src[rr][cc];
                            ++count;
                        }
                    }

                    if (r > 0) {
                        sum += dst[r - 1][c];
                        ++count;
                    }
                    if (c > 0) {
                        sum += dst[r][c - 1];
                        ++count;
                    }

                    dst[r][c] = sum / count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighborhood_blend(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int br, bc, r, c, rr;

    for (br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;
                    int sum = 0;
                    int span = c1 - c0 + 1;

                    size_t vl = __riscv_vsetvl_e32m1((size_t)span);
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
                    for (rr = r0; rr <= r1; ++rr) {
                        vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)&src[rr][c0], vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vsrc, vl);
                    }
                    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vl), vl);
                    sum += (int)__riscv_vmv_x_s_i32m1_i32(vred);
                    int count = span * (r1 - r0 + 1);

                    if (r > 0) {
                        sum += dst[r - 1][c];
                        ++count;
                    }
                    if (c > 0) {
                        sum += dst[r][c - 1];
                        ++count;
                    }

                    dst[r][c] = sum / count;
                }
            }
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2993
 * Dataset record id: teacher::codenet_6f00c9b8a5653854_variant_b::grounded_direct_v1
 * sample_id: codenet_6f00c9b8a5653854_variant_b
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
void prioritize_dense_neighbors(int rows, int cols, int matrix[rows][cols]) {
    int active = rows < cols ? rows : cols;

    for (int curr = active; curr > 1; --curr) {
        int best_r = 0;
        int best_c = 0;
        long best_score = 0;
        int initialized = 0;

        for (int r = 0; r < curr; ++r) {
            for (int c = 0; c < curr; ++c) {
                long score = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= curr) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= curr) {
                            continue;
                        }
                        score += matrix[rr][cc];
                    }
                }

                if (!initialized || score > best_score) {
                    best_score = score;
                    best_r = r;
                    best_c = c;
                    initialized = 1;
                }
            }
        }

        if (best_c != curr - 1) {
            for (int l = 0, r = best_c; l < r; ++l, --r) {
                int tmp = matrix[best_r][l];
                matrix[best_r][l] = matrix[best_r][r];
                matrix[best_r][r] = tmp;
            }
            for (int l = 0, r = curr - 1; l < r; ++l, --r) {
                int tmp = matrix[best_r][l];
                matrix[best_r][l] = matrix[best_r][r];
                matrix[best_r][r] = tmp;
            }
            best_c = curr - 1;
        }

        if (best_r != curr - 1) {
            for (int t = 0, b = best_r; t < b; ++t, --b) {
                int tmp = matrix[t][best_c];
                matrix[t][best_c] = matrix[b][best_c];
                matrix[b][best_c] = tmp;
            }
            for (int t = 0, b = curr - 1; t < b; ++t, --b) {
                int tmp = matrix[t][best_c];
                matrix[t][best_c] = matrix[b][best_c];
                matrix[b][best_c] = tmp;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prioritize_dense_neighbors(int rows, int cols, int matrix[rows][cols]) {
    int active = rows < cols ? rows : cols;

    for (int curr = active; curr > 1; --curr) {
        int best_r = 0;
        int best_c = 0;
        long best_score = 0;
        int initialized = 0;

        for (int r = 0; r < curr; ++r) {
            {
                long score = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if ((unsigned)rr >= (unsigned)curr) {
                        continue;
                    }
                    score += (long)matrix[rr][0];
                    score += (long)matrix[rr][1];
                }
                if (!initialized || score > best_score) {
                    best_score = score;
                    best_r = r;
                    best_c = 0;
                    initialized = 1;
                }
            }

            if (curr > 2) {
                const int *rowm = (r > 0) ? matrix[r - 1] : (const int *)0;
                const int *row0 = matrix[r];
                const int *rowp = (r + 1 < curr) ? matrix[r + 1] : (const int *)0;

                int c = 1;
                while (c <= curr - 2) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(curr - 1 - c));

                    const int32_t *p0 = (const int32_t *)(row0 + (c - 1));
                    vint32m1_t s = __riscv_vle32_v_i32m1(p0, vl);
                    s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(p0 + 1, vl), vl);
                    s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(p0 + 2, vl), vl);

                    if (rowm) {
                        const int32_t *pm = (const int32_t *)(rowm + (c - 1));
                        vint32m1_t hm = __riscv_vle32_v_i32m1(pm, vl);
                        hm = __riscv_vadd_vv_i32m1(hm, __riscv_vle32_v_i32m1(pm + 1, vl), vl);
                        hm = __riscv_vadd_vv_i32m1(hm, __riscv_vle32_v_i32m1(pm + 2, vl), vl);
                        s = __riscv_vadd_vv_i32m1(s, hm, vl);
                    }
                    if (rowp) {
                        const int32_t *pp = (const int32_t *)(rowp + (c - 1));
                        vint32m1_t hp = __riscv_vle32_v_i32m1(pp, vl);
                        hp = __riscv_vadd_vv_i32m1(hp, __riscv_vle32_v_i32m1(pp + 1, vl), vl);
                        hp = __riscv_vadd_vv_i32m1(hp, __riscv_vle32_v_i32m1(pp + 2, vl), vl);
                        s = __riscv_vadd_vv_i32m1(s, hp, vl);
                    }

                    vint32m1_t vmin = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vl);
                    vint32m1_t vmax = __riscv_vredmax_vs_i32m1_i32m1(s, vmin, vl);
                    int chunk_max = __riscv_vmv_x_s_i32m1_i32(vmax);
                    long chunk_max_l = (long)chunk_max;
                    if (!initialized || chunk_max_l > best_score) {
                        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(s, chunk_max, vl);
                        long first = __riscv_vfirst_m_b32(meq, vl);
                        best_score = chunk_max_l;
                        best_r = r;
                        best_c = c + (int)first;
                        initialized = 1;
                    }

                    c += (int)vl;
                }
            }

            {
                int c = curr - 1;
                long score = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if ((unsigned)rr >= (unsigned)curr) {
                        continue;
                    }
                    score += (long)matrix[rr][c - 1];
                    score += (long)matrix[rr][c];
                }
                if (score > best_score) {
                    best_score = score;
                    best_r = r;
                    best_c = c;
                    initialized = 1;
                }
            }
        }

        if (best_c != curr - 1) {
            for (int l = 0, r = best_c; l < r; ++l, --r) {
                int tmp = matrix[best_r][l];
                matrix[best_r][l] = matrix[best_r][r];
                matrix[best_r][r] = tmp;
            }
            for (int l = 0, r = curr - 1; l < r; ++l, --r) {
                int tmp = matrix[best_r][l];
                matrix[best_r][l] = matrix[best_r][r];
                matrix[best_r][r] = tmp;
            }
            best_c = curr - 1;
        }

        if (best_r != curr - 1) {
            for (int t = 0, b = best_r; t < b; ++t, --b) {
                int tmp = matrix[t][best_c];
                matrix[t][best_c] = matrix[b][best_c];
                matrix[b][best_c] = tmp;
            }
            for (int t = 0, b = curr - 1; t < b; ++t, --b) {
                int tmp = matrix[t][best_c];
                matrix[t][best_c] = matrix[b][best_c];
                matrix[b][best_c] = tmp;
            }
        }
    }
}

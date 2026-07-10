/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6709
 * Dataset record id: teacher::codenet_3026a15df126cdad_variant_b::grounded_direct_v1
 * sample_id: codenet_3026a15df126cdad_variant_b
 * split: val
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
int neighborhood_consistency_score(int rows, int cols,
                                   const int a[rows][cols],
                                   const int b[rows][cols],
                                   int score_map[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int qualified = 0;

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int top = (i > 0) ? (i - 1) : i;
            int bottom = (i + 1 < rows) ? (i + 1) : i;
            int left = (j > 0) ? (j - 1) : j;
            int right = (j + 1 < cols) ? (j + 1) : j;

            int local_hits = 0;
            for (int r = top; r <= bottom; ++r) {
                for (int c = left; c <= right; ++c) {
                    if (a[r][c] == b[r][c]) {
                        local_hits++;
                    }
                }
            }

            score_map[i][j] = local_hits;
            if (local_hits >= 5) {
                qualified++;
            }
        }
    }

    return qualified;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_consistency_score(int rows, int cols, const int a[rows][cols], const int b[rows][cols], int score_map[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int qualified = 0;

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int top = (i > 0) ? (i - 1) : i;
                int bottom = (i + 1 < rows) ? (i + 1) : i;
                int left = (j > 0) ? (j - 1) : j;
                int right = (j + 1 < cols) ? (j + 1) : j;

                int local_hits = 0;
                for (int r = top; r <= bottom; ++r) {
                    for (int c = left; c <= right; ++c) {
                        if (a[r][c] == b[r][c]) {
                            local_hits++;
                        }
                    }
                }

                score_map[i][j] = local_hits;
                if (local_hits >= 5) {
                    qualified++;
                }
            }
        }
        return qualified;
    }

    for (int i = 0; i < rows; ++i) {
        if (i == 0 || i == rows - 1) {
            for (int j = 0; j < cols; ++j) {
                int top = (i > 0) ? (i - 1) : i;
                int bottom = (i + 1 < rows) ? (i + 1) : i;
                int left = (j > 0) ? (j - 1) : j;
                int right = (j + 1 < cols) ? (j + 1) : j;

                int local_hits = 0;
                for (int r = top; r <= bottom; ++r) {
                    for (int c = left; c <= right; ++c) {
                        if (a[r][c] == b[r][c]) {
                            local_hits++;
                        }
                    }
                }

                score_map[i][j] = local_hits;
                if (local_hits >= 5) {
                    qualified++;
                }
            }
            continue;
        }

        {
            int j = 0;
            {
                int top = i - 1;
                int bottom = i + 1;
                int left = 0;
                int right = (cols > 1) ? 1 : 0;

                int local_hits = 0;
                for (int r = top; r <= bottom; ++r) {
                    for (int c = left; c <= right; ++c) {
                        if (a[r][c] == b[r][c]) {
                            local_hits++;
                        }
                    }
                }
                score_map[i][j] = local_hits;
                if (local_hits >= 5) {
                    qualified++;
                }
            }

            {
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
                vint32m1_t vqacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                for (j = 1; j < cols - 1; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));
                    vint32m1_t vhits = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                    const int *a0 = &a[i - 1][j - 1];
                    const int *b0 = &b[i - 1][j - 1];
                    const int *a1 = &a[i][j - 1];
                    const int *b1 = &b[i][j - 1];
                    const int *a2 = &a[i + 1][j - 1];
                    const int *b2 = &b[i + 1][j - 1];

                    vint32m1_t va, vb;
                    vbool32_t m;

                    va = __riscv_vle32_v_i32m1(a0, vl);
                    vb = __riscv_vle32_v_i32m1(b0, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vhits = __riscv_vadd_vv_i32m1(vhits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

                    va = __riscv_vle32_v_i32m1(a0 + 1, vl);
                    vb = __riscv_vle32_v_i32m1(b0 + 1, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vhits = __riscv_vadd_vv_i32m1(vhits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

                    va = __riscv_vle32_v_i32m1(a0 + 2, vl);
                    vb = __riscv_vle32_v_i32m1(b0 + 2, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vhits = __riscv_vadd_vv_i32m1(vhits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

                    va = __riscv_vle32_v_i32m1(a1, vl);
                    vb = __riscv_vle32_v_i32m1(b1, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vhits = __riscv_vadd_vv_i32m1(vhits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

                    va = __riscv_vle32_v_i32m1(a1 + 1, vl);
                    vb = __riscv_vle32_v_i32m1(b1 + 1, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vhits = __riscv_vadd_vv_i32m1(vhits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

                    va = __riscv_vle32_v_i32m1(a1 + 2, vl);
                    vb = __riscv_vle32_v_i32m1(b1 + 2, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vhits = __riscv_vadd_vv_i32m1(vhits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

                    va = __riscv_vle32_v_i32m1(a2, vl);
                    vb = __riscv_vle32_v_i32m1(b2, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vhits = __riscv_vadd_vv_i32m1(vhits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

                    va = __riscv_vle32_v_i32m1(a2 + 1, vl);
                    vb = __riscv_vle32_v_i32m1(b2 + 1, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vhits = __riscv_vadd_vv_i32m1(vhits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

                    va = __riscv_vle32_v_i32m1(a2 + 2, vl);
                    vb = __riscv_vle32_v_i32m1(b2 + 2, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vhits = __riscv_vadd_vv_i32m1(vhits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

                    __riscv_vse32_v_i32m1((int32_t *)&score_map[i][j], vhits, vl);

                    vbool32_t mq = __riscv_vmsgt_vx_i32m1_b32(vhits, 4, vl);
                    vint32m1_t vq = __riscv_vmerge_vxm_i32m1(vzero, 1, mq, vl);
                    vqacc = __riscv_vadd_vv_i32m1_tu(vqacc, vqacc, vq, vl);

                    j += (int)vl;
                }

                {
                    vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vlmax);
                    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vqacc, vzero2, vlmax);
                    int32_t sum_buf = 0;
                    __riscv_vse32_v_i32m1(&sum_buf, vsum, (size_t)1);
                    qualified += (int)sum_buf;
                }
            }

            if (cols - 1 > 0) {
                j = cols - 1;
                int top = i - 1;
                int bottom = i + 1;
                int left = (cols - 2 >= 0) ? (cols - 2) : 0;
                int right = cols - 1;

                int local_hits = 0;
                for (int r = top; r <= bottom; ++r) {
                    for (int c = left; c <= right; ++c) {
                        if (a[r][c] == b[r][c]) {
                            local_hits++;
                        }
                    }
                }
                score_map[i][j] = local_hits;
                if (local_hits >= 5) {
                    qualified++;
                }
            }
        }
    }

    return qualified;
}

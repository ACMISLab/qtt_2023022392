/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0500
 * Dataset record id: teacher::codenet_0e95635faa43c01c_variant_b::grounded_direct_v1
 * sample_id: codenet_0e95635faa43c01c_variant_b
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
int count_block_balance_patterns(int rows, int cols, const int a[rows][cols], int target) {
    int ans = 0;
    if (rows < 4 || cols < 4) {
        return 0;
    }

    for (int r = 0; r <= rows - 4; ++r) {
        for (int c = 0; c <= cols - 4; ++c) {
            int row_sum[4] = {0, 0, 0, 0};
            int col_sum[4] = {0, 0, 0, 0};

            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    int v = a[r + i][c + j];
                    row_sum[i] += v;
                    col_sum[j] += v;
                }
            }

            for (unsigned rm = 1; rm < 16; ++rm) {
                int rs = 0;
                for (int i = 0; i < 4; ++i) {
                    if ((rm >> i) & 1u) {
                        rs += row_sum[i];
                    }
                }

                for (unsigned cm = 1; cm < 16; ++cm) {
                    int cs = 0;
                    for (int j = 0; j < 4; ++j) {
                        if ((cm >> j) & 1u) {
                            cs += col_sum[j];
                        }
                    }
                    if (rs - cs == target) {
                        ++ans;
                    }
                }
            }
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_balance_patterns(int rows, int cols, const int a[rows][cols], int target)
{
    int ans = 0;
    if (rows < 4 || cols < 4) {
        return 0;
    }

    int window_cols = cols - 3;
    for (int r = 0; r <= rows - 4; ++r) {
        int c = 0;
        while (c < window_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(window_cols - c));

            const int *p0 = &a[r][c];
            const int *p1 = &a[r + 1][c];
            const int *p2 = &a[r + 2][c];
            const int *p3 = &a[r + 3][c];

            vint32m1_t v00 = __riscv_vle32_v_i32m1(p0, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(p0 + 1, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(p0 + 2, vl);
            vint32m1_t v03 = __riscv_vle32_v_i32m1(p0 + 3, vl);

            vint32m1_t v10 = __riscv_vle32_v_i32m1(p1, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(p1 + 1, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(p1 + 2, vl);
            vint32m1_t v13 = __riscv_vle32_v_i32m1(p1 + 3, vl);

            vint32m1_t v20 = __riscv_vle32_v_i32m1(p2, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(p2 + 1, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(p2 + 2, vl);
            vint32m1_t v23 = __riscv_vle32_v_i32m1(p2 + 3, vl);

            vint32m1_t v30 = __riscv_vle32_v_i32m1(p3, vl);
            vint32m1_t v31 = __riscv_vle32_v_i32m1(p3 + 1, vl);
            vint32m1_t v32 = __riscv_vle32_v_i32m1(p3 + 2, vl);
            vint32m1_t v33 = __riscv_vle32_v_i32m1(p3 + 3, vl);

            vint32m1_t row0 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v00, v01, vl), __riscv_vadd_vv_i32m1(v02, v03, vl), vl);
            vint32m1_t row1 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v10, v11, vl), __riscv_vadd_vv_i32m1(v12, v13, vl), vl);
            vint32m1_t row2 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v20, v21, vl), __riscv_vadd_vv_i32m1(v22, v23, vl), vl);
            vint32m1_t row3 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v30, v31, vl), __riscv_vadd_vv_i32m1(v32, v33, vl), vl);

            vint32m1_t col0 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v00, v10, vl), __riscv_vadd_vv_i32m1(v20, v30, vl), vl);
            vint32m1_t col1 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v01, v11, vl), __riscv_vadd_vv_i32m1(v21, v31, vl), vl);
            vint32m1_t col2 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v02, v12, vl), __riscv_vadd_vv_i32m1(v22, v32, vl), vl);
            vint32m1_t col3 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v03, v13, vl), __riscv_vadd_vv_i32m1(v23, v33, vl), vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            for (int rm = 1; rm < 16; ++rm) {
                vint32m1_t rs = vzero;
                if (rm & 1) {
                    rs = __riscv_vadd_vv_i32m1(rs, row0, vl);
                }
                if (rm & 2) {
                    rs = __riscv_vadd_vv_i32m1(rs, row1, vl);
                }
                if (rm & 4) {
                    rs = __riscv_vadd_vv_i32m1(rs, row2, vl);
                }
                if (rm & 8) {
                    rs = __riscv_vadd_vv_i32m1(rs, row3, vl);
                }

                for (int cm = 1; cm < 16; ++cm) {
                    vint32m1_t cs = vzero;
                    if (cm & 1) {
                        cs = __riscv_vadd_vv_i32m1(cs, col0, vl);
                    }
                    if (cm & 2) {
                        cs = __riscv_vadd_vv_i32m1(cs, col1, vl);
                    }
                    if (cm & 4) {
                        cs = __riscv_vadd_vv_i32m1(cs, col2, vl);
                    }
                    if (cm & 8) {
                        cs = __riscv_vadd_vv_i32m1(cs, col3, vl);
                    }

                    vint32m1_t diff = __riscv_vsub_vv_i32m1(rs, cs, vl);
                    vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(diff, target, vl);
                    ans += (int)__riscv_vcpop_m_b32(eq, vl);
                }
            }

            c += (int)vl;
        }
    }

    return ans;
}

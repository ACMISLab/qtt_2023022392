/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1128
 * Dataset record id: teacher::codenet_27cfa960c78ac080_variant_b::grounded_direct_v1
 * sample_id: codenet_27cfa960c78ac080_variant_b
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
int matrix_block_stat(const int *a, int rows, int cols, int stride, int c, int m, int block_size) {
    if (rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }
    if (block_size <= 0) {
        block_size = 1;
    }

    if (c == 0) {
        if (m >= 0) {
            return m;
        }
        m = a[0];
        for (int r = 0; r < rows; ++r) {
            const int *row = a + r * stride;
            int start = (r == 0) ? 1 : 0;
            for (int col = start; col < cols; ++col) {
                if (m < row[col]) {
                    m = row[col];
                }
            }
        }
        return m;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int acc = 0;
    for (int br = 1; br < rows - 1; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                const int *up = a + (r - 1) * stride;
                const int *mid = a + r * stride;
                const int *down = a + (r + 1) * stride;

                for (int col = bc; col < c_end; ++col) {
                    int neighborhood =
                        up[col - 1] + up[col] + up[col + 1] +
                        mid[col - 1] + mid[col] + mid[col + 1] +
                        down[col - 1] + down[col] + down[col + 1];

                    acc += (neighborhood >= m) ? (neighborhood - m) : (m - neighborhood);
                }
            }
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_block_stat(const int *a, int rows, int cols, int stride, int c, int m, int block_size)
{
    if (rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }
    if (block_size <= 0) {
        block_size = 1;
    }

    if (c == 0) {
        if (m >= 0) {
            return m;
        }

        int maxv = a[0];
        const size_t vlmax = __riscv_vsetvl_e32m8((size_t)cols);
        vint32m8_t vmax = __riscv_vmv_v_x_i32m8(maxv, vlmax);

        for (int r = 0; r < rows; ++r) {
            const int *row = a + (ptrdiff_t)r * (ptrdiff_t)stride;
            for (int col = 0; col < cols;) {
                const size_t vl = __riscv_vsetvl_e32m8((size_t)(cols - col));
                const vint32m8_t v = __riscv_vle32_v_i32m8(row + col, vl);
                vmax = __riscv_vmax_vv_i32m8(vmax, v, vl);
                col += (int)vl;
            }
        }

        int maxbuf[vlmax];
        __riscv_vse32_v_i32m8(maxbuf, vmax, vlmax);
        for (size_t i = 0; i < vlmax; ++i) {
            if (maxv < maxbuf[i]) {
                maxv = maxbuf[i];
            }
        }
        return maxv;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m8((size_t)(cols - 2));
    vint32m8_t vacc = __riscv_vmv_v_x_i32m8(0, vlmax);

    for (int br = 1; br < rows - 1; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                const int *up = a + (ptrdiff_t)(r - 1) * (ptrdiff_t)stride;
                const int *mid = a + (ptrdiff_t)r * (ptrdiff_t)stride;
                const int *down = a + (ptrdiff_t)(r + 1) * (ptrdiff_t)stride;

                for (int col = bc; col < c_end;) {
                    const size_t vl = __riscv_vsetvl_e32m8((size_t)(c_end - col));

                    const vint32m8_t up_l = __riscv_vle32_v_i32m8(up + col - 1, vl);
                    const vint32m8_t up_c = __riscv_vle32_v_i32m8(up + col, vl);
                    const vint32m8_t up_r = __riscv_vle32_v_i32m8(up + col + 1, vl);

                    const vint32m8_t mid_l = __riscv_vle32_v_i32m8(mid + col - 1, vl);
                    const vint32m8_t mid_c = __riscv_vle32_v_i32m8(mid + col, vl);
                    const vint32m8_t mid_r = __riscv_vle32_v_i32m8(mid + col + 1, vl);

                    const vint32m8_t down_l = __riscv_vle32_v_i32m8(down + col - 1, vl);
                    const vint32m8_t down_c = __riscv_vle32_v_i32m8(down + col, vl);
                    const vint32m8_t down_r = __riscv_vle32_v_i32m8(down + col + 1, vl);

                    vint32m8_t sum = __riscv_vadd_vv_i32m8(up_l, up_c, vl);
                    sum = __riscv_vadd_vv_i32m8(sum, up_r, vl);
                    sum = __riscv_vadd_vv_i32m8(sum, mid_l, vl);
                    sum = __riscv_vadd_vv_i32m8(sum, mid_c, vl);
                    sum = __riscv_vadd_vv_i32m8(sum, mid_r, vl);
                    sum = __riscv_vadd_vv_i32m8(sum, down_l, vl);
                    sum = __riscv_vadd_vv_i32m8(sum, down_c, vl);
                    sum = __riscv_vadd_vv_i32m8(sum, down_r, vl);

                    const vint32m8_t diff = __riscv_vsub_vx_i32m8(sum, m, vl);
                    const vint32m8_t neg = __riscv_vneg_v_i32m8(diff, vl);
                    const vint32m8_t ad = __riscv_vmax_vv_i32m8(diff, neg, vl);

                    vacc = __riscv_vadd_vv_i32m8(vacc, ad, vl);
                    col += (int)vl;
                }
            }
        }
    }

    const vint32m1_t vtotal = __riscv_vredsum_vs_i32m8_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vtotal);
}

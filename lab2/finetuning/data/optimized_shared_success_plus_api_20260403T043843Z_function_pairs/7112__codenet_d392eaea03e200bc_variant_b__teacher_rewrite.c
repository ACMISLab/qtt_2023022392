/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7112
 * Dataset record id: teacher::codenet_d392eaea03e200bc_variant_b::grounded_direct_v1
 * sample_id: codenet_d392eaea03e200bc_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void block_neighborhood_blend(const int *matrix, int *output, int rows, int cols, int block_h, int block_w) {
    if (!matrix || !output || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int keep = matrix[r * cols + c];
                    int sum = 0;
                    int cnt = 0;

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < br || rr >= r_end) {
                            continue;
                        }
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < bc || cc >= c_end) {
                                continue;
                            }
                            int v = matrix[rr * cols + cc];
                            if (v > keep) {
                                keep = v;
                            }
                            sum += v;
                            cnt++;
                        }
                    }

                    output[r * cols + c] = (keep + (sum / cnt)) / 2;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighborhood_blend(const int *matrix, int *output, int rows, int cols, int block_h, int block_w)
{
    if (!matrix || !output || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            const int bh = r_end - br;
            const int bw = c_end - bc;

            if (bh < 3 || bw < 3) {
                for (int r = br; r < r_end; ++r) {
                    for (int c = bc; c < c_end; ++c) {
                        int keep = matrix[r * cols + c];
                        int sum = 0;
                        int cnt = 0;

                        for (int rr = r - 1; rr <= r + 1; ++rr) {
                            if (rr < br || rr >= r_end) continue;
                            const int *rowp = matrix + rr * cols;
                            for (int cc = c - 1; cc <= c + 1; ++cc) {
                                if (cc < bc || cc >= c_end) continue;
                                int v = rowp[cc];
                                if (v > keep) keep = v;
                                sum += v;
                                cnt += 1;
                            }
                        }

                        output[r * cols + c] = (keep + (sum / cnt)) / 2;
                    }
                }
                continue;
            }

            for (int r = br; r < r_end; ++r) {
                if (r == br || r + 1 == r_end) {
                    for (int c = bc; c < c_end; ++c) {
                        int keep = matrix[r * cols + c];
                        int sum = 0;
                        int cnt = 0;

                        for (int rr = r - 1; rr <= r + 1; ++rr) {
                            if (rr < br || rr >= r_end) continue;
                            const int *rowp = matrix + rr * cols;
                            for (int cc = c - 1; cc <= c + 1; ++cc) {
                                if (cc < bc || cc >= c_end) continue;
                                int v = rowp[cc];
                                if (v > keep) keep = v;
                                sum += v;
                                cnt += 1;
                            }
                        }

                        output[r * cols + c] = (keep + (sum / cnt)) / 2;
                    }
                    continue;
                }

                {
                    int c = bc;
                    int keep = matrix[r * cols + c];
                    int sum = 0;
                    int cnt = 0;

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        const int *rowp = matrix + rr * cols;
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < bc || cc >= c_end) continue;
                            int v = rowp[cc];
                            if (v > keep) keep = v;
                            sum += v;
                            cnt += 1;
                        }
                    }
                    output[r * cols + c] = (keep + (sum / cnt)) / 2;
                }

                int c = bc + 1;
                const int interior_end = c_end - 1;
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    const int *row_m1 = matrix + (r - 1) * cols + c;
                    const int *row_0 = matrix + r * cols + c;
                    const int *row_p1 = matrix + (r + 1) * cols + c;

                    vint32m1_t a0 = __riscv_vle32_v_i32m1(row_m1 - 1, vl);
                    vint32m1_t a1 = __riscv_vle32_v_i32m1(row_m1, vl);
                    vint32m1_t a2 = __riscv_vle32_v_i32m1(row_m1 + 1, vl);

                    vint32m1_t b0 = __riscv_vle32_v_i32m1(row_0 - 1, vl);
                    vint32m1_t b1 = __riscv_vle32_v_i32m1(row_0, vl);
                    vint32m1_t b2 = __riscv_vle32_v_i32m1(row_0 + 1, vl);

                    vint32m1_t c0 = __riscv_vle32_v_i32m1(row_p1 - 1, vl);
                    vint32m1_t c1 = __riscv_vle32_v_i32m1(row_p1, vl);
                    vint32m1_t c2 = __riscv_vle32_v_i32m1(row_p1 + 1, vl);

                    vint32m1_t vmax = __riscv_vmax_vv_i32m1(a0, a1, vl);
                    vmax = __riscv_vmax_vv_i32m1(vmax, a2, vl);
                    vmax = __riscv_vmax_vv_i32m1(vmax, b0, vl);
                    vmax = __riscv_vmax_vv_i32m1(vmax, b1, vl);
                    vmax = __riscv_vmax_vv_i32m1(vmax, b2, vl);
                    vmax = __riscv_vmax_vv_i32m1(vmax, c0, vl);
                    vmax = __riscv_vmax_vv_i32m1(vmax, c1, vl);
                    vmax = __riscv_vmax_vv_i32m1(vmax, c2, vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(a0, a1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, a2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, b0, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, b1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, b2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, c0, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, c1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, c2, vl);

                    vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, 9, vl);
                    vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vmax, vavg, vl);
                    vint32m1_t vout = __riscv_vdiv_vx_i32m1(vtmp, 2, vl);

                    __riscv_vse32_v_i32m1(output + r * cols + c, vout, vl);
                    c += (int)vl;
                }

                {
                    int cc = c_end - 1;
                    int keep = matrix[r * cols + cc];
                    int sum = 0;
                    int cnt = 0;

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        const int *rowp = matrix + rr * cols;
                        for (int ccc = cc - 1; ccc <= cc + 1; ++ccc) {
                            if (ccc < bc || ccc >= c_end) continue;
                            int v = rowp[ccc];
                            if (v > keep) keep = v;
                            sum += v;
                            cnt += 1;
                        }
                    }
                    output[r * cols + cc] = (keep + (sum / cnt)) / 2;
                }
            }
        }
    }
}

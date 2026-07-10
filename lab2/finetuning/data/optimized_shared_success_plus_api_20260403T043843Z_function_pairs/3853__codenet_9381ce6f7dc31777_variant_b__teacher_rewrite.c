/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3853
 * Dataset record id: teacher::codenet_9381ce6f7dc31777_variant_b::grounded_direct_v1
 * sample_id: codenet_9381ce6f7dc31777_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void midpoint_block_stencil_update(
    int rows,
    int cols,
    int block_size,
    double x,
    double dx,
    const double y[rows][cols],
    const double dy[rows][cols],
    double out[rows][cols]
) {
    int i, j, bi, bj;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (block_size <= 0) {
        block_size = (rows > cols) ? rows : cols;
    }

    {
        double tmp_x = x + 0.5 * dx;
        double scale = 1.0 + 0.05 * tmp_x;

        for (i = 0; i < rows; ++i) {
            for (j = 0; j < cols; ++j) {
                out[i][j] = y[i][j] + 0.5 * dx * dy[i][j];
            }
        }

        if (rows < 3 || cols < 3) {
            return;
        }

        for (bi = 1; bi < rows - 1; bi += block_size) {
            int i_end = bi + block_size;
            if (i_end > rows - 1) {
                i_end = rows - 1;
            }

            for (bj = 1; bj < cols - 1; bj += block_size) {
                int j_end = bj + block_size;
                if (j_end > cols - 1) {
                    j_end = cols - 1;
                }

                for (i = bi; i < i_end; ++i) {
                    for (j = bj; j < j_end; ++j) {
                        double c = y[i][j] + 0.5 * dx * dy[i][j];
                        double n = y[i - 1][j] + 0.5 * dx * dy[i - 1][j];
                        double s = y[i + 1][j] + 0.5 * dx * dy[i + 1][j];
                        double w = y[i][j - 1] + 0.5 * dx * dy[i][j - 1];
                        double e = y[i][j + 1] + 0.5 * dx * dy[i][j + 1];
                        double lap = 0.25 * (n + s + w + e) - c;
                        out[i][j] = c + dx * scale * lap;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void midpoint_block_stencil_update(int rows, int cols, int block_size, double x, double dx, const double y[rows][cols], const double dy[rows][cols], double out[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (block_size <= 0) {
        block_size = (rows > cols) ? rows : cols;
    }

    {
        double tmp_x = x + 0.5 * dx;
        double scale = 1.0 + 0.05 * tmp_x;
        double half_dx = 0.5 * dx;
        double nb_scale = 0.25 * dx * scale;
        double c_scale = 1.0 - dx * scale;

        for (int i = 0; i < rows; ++i) {
            int j = 0;
            while (j < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - j));
                vfloat64m1_t vy = __riscv_vle64_v_f64m1(&y[i][j], vl);
                vfloat64m1_t vdy = __riscv_vle64_v_f64m1(&dy[i][j], vl);
                vfloat64m1_t vtmp = __riscv_vfmul_vf_f64m1(vdy, half_dx, vl);
                vfloat64m1_t vc = __riscv_vfadd_vv_f64m1(vy, vtmp, vl);
                __riscv_vse64_v_f64m1(&out[i][j], vc, vl);
                j += (int)vl;
            }
        }

        if (rows < 3 || cols < 3) {
            return;
        }

        double prev_row[cols];
        double curr_row[cols];

        {
            int j = 0;
            while (j < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - j));
                vfloat64m1_t v = __riscv_vle64_v_f64m1(&out[0][j], vl);
                __riscv_vse64_v_f64m1(&prev_row[j], v, vl);
                j += (int)vl;
            }
        }

        double *prev = prev_row;
        double *curr = curr_row;

        for (int i = 1; i + 1 < rows; ++i) {
            {
                int j = 0;
                while (j < cols) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - j));
                    vfloat64m1_t v = __riscv_vle64_v_f64m1(&out[i][j], vl);
                    __riscv_vse64_v_f64m1(&curr[j], v, vl);
                    j += (int)vl;
                }
            }

            out[i][0] = curr[0];
            out[i][cols - 1] = curr[cols - 1];

            int j = 1;
            while (j + 1 < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - 1 - j));

                vfloat64m1_t vc = __riscv_vle64_v_f64m1(&curr[j], vl);
                vfloat64m1_t vn = __riscv_vle64_v_f64m1(&prev[j], vl);
                vfloat64m1_t vs = __riscv_vle64_v_f64m1(&out[i + 1][j], vl);
                vfloat64m1_t vw = __riscv_vle64_v_f64m1(&curr[j - 1], vl);
                vfloat64m1_t ve = __riscv_vle64_v_f64m1(&curr[j + 1], vl);

                vfloat64m1_t vsum = __riscv_vfadd_vv_f64m1(vn, vs, vl);
                vsum = __riscv_vfadd_vv_f64m1(vsum, vw, vl);
                vsum = __riscv_vfadd_vv_f64m1(vsum, ve, vl);

                vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vc, c_scale, vl);
                vfloat64m1_t vnb = __riscv_vfmul_vf_f64m1(vsum, nb_scale, vl);
                vout = __riscv_vfadd_vv_f64m1(vout, vnb, vl);

                __riscv_vse64_v_f64m1(&out[i][j], vout, vl);
                j += (int)vl;
            }

            double *tmp = prev;
            prev = curr;
            curr = tmp;
        }
    }
}

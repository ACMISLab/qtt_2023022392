/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0462
 * Dataset record id: teacher::codenet_0b5191bf1316f859_variant_b::grounded_direct_v1
 * sample_id: codenet_0b5191bf1316f859_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void project_weekly_grid_budget(const double *grid, double *out, int rows, int cols, int weeks, double weekly_rate, int round_step) {
    if (!grid || !out || rows <= 0 || cols <= 0 || weeks < 0 || round_step <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double value = grid[r * cols + c];

            for (int w = 0; w < weeks; ++w) {
                double neighbor_sum = 0.0;
                int neighbor_count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }

                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }

                        neighbor_sum += grid[nr * cols + nc];
                        neighbor_count++;
                    }
                }

                double neighbor_avg = neighbor_sum / (double)neighbor_count;
                value = value * (1.0 + weekly_rate) + 0.02 * neighbor_avg;

                long long units = (long long)(value / (double)round_step);
                if ((double)units * (double)round_step < value) {
                    units++;
                }
                value = (double)units * (double)round_step;
            }

            out[r * cols + c] = value;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void project_weekly_grid_budget(const double *grid,
                               double *out,
                               int rows,
                               int cols,
                               int weeks,
                               double weekly_rate,
                               int round_step)
{
    if (!grid || !out || rows <= 0 || cols <= 0 || weeks < 0 || round_step <= 0) {
        return;
    }

    const int total = rows * cols;
    if (weeks == 0) {
        for (int i = 0; i < total;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(total - i));
            vfloat64m1_t v = __riscv_vle64_v_f64m1(grid + i, vl);
            __riscv_vse64_v_f64m1(out + i, v, vl);
            i += (int)vl;
        }
        return;
    }

    const double grow = 1.0 + weekly_rate;
    const double step_d = (double)round_step;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                double neighbor_sum = 0.0;
                int neighbor_count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }

                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }

                        neighbor_sum += grid[nr * cols + nc];
                        neighbor_count++;
                    }
                }

                const double neighbor_avg =
                    neighbor_sum / (double)neighbor_count;
                const double neighbor_term = 0.02 * neighbor_avg;

                double value = grid[r * cols + c];
                for (int w = 0; w < weeks; ++w) {
                    value = value * grow + neighbor_term;

                    long long units = (long long)(value / step_d);
                    if ((double)units * step_d < value) {
                        units++;
                    }
                    value = (double)units * step_d;
                }

                out[r * cols + c] = value;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                continue;
            }

            double neighbor_sum = 0.0;
            int neighbor_count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    neighbor_sum += grid[nr * cols + nc];
                    neighbor_count++;
                }
            }

            const double neighbor_avg = neighbor_sum / (double)neighbor_count;
            const double neighbor_term = 0.02 * neighbor_avg;

            double value = grid[r * cols + c];
            for (int w = 0; w < weeks; ++w) {
                value = value * grow + neighbor_term;

                long long units = (long long)(value / step_d);
                if ((double)units * step_d < value) {
                    units++;
                }
                value = (double)units * step_d;
            }

            out[r * cols + c] = value;
        }
    }

    const double k_interior = 0.02 / 9.0;
    for (int r = 1; r < rows - 1; ++r) {
        const double *rowm = grid + (ptrdiff_t)(r - 1) * (ptrdiff_t)cols;
        const double *row0 = rowm + cols;
        const double *rowp = row0 + cols;
        double *out_row = out + (ptrdiff_t)r * (ptrdiff_t)cols;

        for (int c = 1; c < cols - 1;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - 1 - c));

            vfloat64m1_t sum = __riscv_vle64_v_f64m1(rowm + c - 1, vl);
            sum = __riscv_vfadd_vv_f64m1(sum,
                                         __riscv_vle64_v_f64m1(rowm + c, vl),
                                         vl);
            sum = __riscv_vfadd_vv_f64m1(sum,
                                         __riscv_vle64_v_f64m1(rowm + c + 1, vl),
                                         vl);
            sum = __riscv_vfadd_vv_f64m1(sum,
                                         __riscv_vle64_v_f64m1(row0 + c - 1, vl),
                                         vl);
            sum = __riscv_vfadd_vv_f64m1(sum,
                                         __riscv_vle64_v_f64m1(row0 + c, vl),
                                         vl);
            sum = __riscv_vfadd_vv_f64m1(sum,
                                         __riscv_vle64_v_f64m1(row0 + c + 1, vl),
                                         vl);
            sum = __riscv_vfadd_vv_f64m1(sum,
                                         __riscv_vle64_v_f64m1(rowp + c - 1, vl),
                                         vl);
            sum = __riscv_vfadd_vv_f64m1(sum,
                                         __riscv_vle64_v_f64m1(rowp + c, vl),
                                         vl);
            sum = __riscv_vfadd_vv_f64m1(sum,
                                         __riscv_vle64_v_f64m1(rowp + c + 1, vl),
                                         vl);

            vfloat64m1_t add_term = __riscv_vfmul_vf_f64m1(sum, k_interior, vl);
            vfloat64m1_t val = __riscv_vle64_v_f64m1(row0 + c, vl);

            for (int w = 0; w < weeks; ++w) {
                val = __riscv_vfmul_vf_f64m1(val, grow, vl);
                val = __riscv_vfadd_vv_f64m1(val, add_term, vl);

                vfloat64m1_t q = __riscv_vfdiv_vf_f64m1(val, step_d, vl);
                vint64m1_t units = __riscv_vfcvt_rtz_x_f_v_i64m1(q, vl);
                vfloat64m1_t units_f =
                    __riscv_vfcvt_f_x_v_f64m1(units, vl);
                vfloat64m1_t prod =
                    __riscv_vfmul_vf_f64m1(units_f, step_d, vl);
                vbool64_t mlt = __riscv_vmflt_vv_f64m1_b64(prod, val, vl);
                prod = __riscv_vfadd_vf_f64m1_m(mlt, prod, step_d, vl);
                val = prod;
            }

            __riscv_vse64_v_f64m1(out_row + c, val, vl);
            c += (int)vl;
        }
    }
}

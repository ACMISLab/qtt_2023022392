/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3601
 * Dataset record id: teacher::codenet_8a6b7ab876480ca2_variant_b::grounded_direct_v1
 * sample_id: codenet_8a6b7ab876480ca2_variant_b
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
int block_relax_until_converged(int rows, int cols, double grid[rows][cols], double scratch[rows][cols], int max_steps, double tolerance)
{
    if (grid == 0 || scratch == 0 || rows < 3 || cols < 3 || max_steps <= 0 || tolerance < 0.0) {
        return -1;
    }

    double (*current)[cols] = grid;
    double (*next)[cols] = scratch;
    int step = 0;

    while (step++ < max_steps) {
        int r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                next[r][c] = current[r][c];
                c++;
            }
            r++;
        }

        int br = 1;
        while (br < rows - 1) {
            int r_end = br + 8;
            if (r_end > rows - 1) {
                r_end = rows - 1;
            }

            int bc = 1;
            while (bc < cols - 1) {
                int c_end = bc + 8;
                if (c_end > cols - 1) {
                    c_end = cols - 1;
                }

                r = br;
                while (r < r_end) {
                    int c = bc;
                    while (c < c_end) {
                        double neighbor_sum = current[r - 1][c] + current[r + 1][c] + current[r][c - 1] + current[r][c + 1];
                        next[r][c] = 0.6 * current[r][c] + 0.1 * neighbor_sum;
                        c++;
                    }
                    r++;
                }

                bc += 8;
            }

            br += 8;
        }

        double max_delta = 0.0;
        r = 1;
        while (r < rows - 1) {
            int c = 1;
            while (c < cols - 1) {
                double delta = next[r][c] - current[r][c];
                if (delta < 0.0) {
                    delta = -delta;
                }
                if (delta > max_delta) {
                    max_delta = delta;
                }
                c++;
            }
            r++;
        }

        if (max_delta <= tolerance) {
            if (next != grid) {
                int i = 0;
                while (i < rows) {
                    int j = 0;
                    while (j < cols) {
                        grid[i][j] = next[i][j];
                        j++;
                    }
                    i++;
                }
            }
            return step;
        }

        {
            double (*tmp)[cols] = current;
            current = next;
            next = tmp;
        }
    }

    if (current != grid) {
        int i = 0;
        while (i < rows) {
            int j = 0;
            while (j < cols) {
                grid[i][j] = current[i][j];
                j++;
            }
            i++;
        }
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_relax_until_converged(int rows, int cols, double grid[rows][cols], double scratch[rows][cols], int max_steps, double tolerance)
{
    if (grid == 0 || scratch == 0 || rows < 3 || cols < 3 || max_steps <= 0 || tolerance < 0.0) {
        return -1;
    }

    double (*current)[cols] = grid;
    double (*next)[cols] = scratch;
    int step = 0;

    while (step++ < max_steps) {
        for (int r = 0; r < rows; r++) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                vfloat64m1_t v = __riscv_vle64_v_f64m1(&current[r][c], vl);
                __riscv_vse64_v_f64m1(&next[r][c], v, vl);
                c += (int)vl;
            }
        }

        int br = 1;
        while (br < rows - 1) {
            int r_end = br + 8;
            if (r_end > rows - 1) {
                r_end = rows - 1;
            }

            int bc = 1;
            while (bc < cols - 1) {
                int c_end = bc + 8;
                if (c_end > cols - 1) {
                    c_end = cols - 1;
                }

                for (int r = br; r < r_end; r++) {
                    int c = bc;
                    while (c < c_end) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(c_end - c));

                        vfloat64m1_t vc = __riscv_vle64_v_f64m1(&current[r][c], vl);
                        vfloat64m1_t vu = __riscv_vle64_v_f64m1(&current[r - 1][c], vl);
                        vfloat64m1_t vd = __riscv_vle64_v_f64m1(&current[r + 1][c], vl);
                        vfloat64m1_t vlft = __riscv_vle64_v_f64m1(&current[r][c - 1], vl);
                        vfloat64m1_t vrgt = __riscv_vle64_v_f64m1(&current[r][c + 1], vl);

                        vfloat64m1_t neighbor = __riscv_vfadd_vv_f64m1(vu, vd, vl);
                        neighbor = __riscv_vfadd_vv_f64m1(neighbor, vlft, vl);
                        neighbor = __riscv_vfadd_vv_f64m1(neighbor, vrgt, vl);

                        vfloat64m1_t out = __riscv_vfmul_vf_f64m1(vc, 0.6, vl);
                        out = __riscv_vfmacc_vf_f64m1(out, 0.1, neighbor, vl);

                        __riscv_vse64_v_f64m1(&next[r][c], out, vl);
                        c += (int)vl;
                    }
                }

                bc += 8;
            }

            br += 8;
        }

        size_t width = (size_t)(cols - 2);
        size_t vlmax = __riscv_vsetvl_e64m1(width);
        size_t full = (width / vlmax) * vlmax;
        size_t rem = width - full;

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vmax_full = vzero;

        size_t vltail = 0;
        vfloat64m1_t tzero = vzero;
        vfloat64m1_t vmax_tail = vzero;
        if (rem) {
            vltail = __riscv_vsetvl_e64m1(rem);
            tzero = __riscv_vfmv_v_f_f64m1(0.0, vltail);
            vmax_tail = tzero;
        }

        for (int r = 1; r < rows - 1; r++) {
            const double *cur = &current[r][1];
            const double *nxt = &next[r][1];

            size_t i = 0;
            while (i < full) {
                vfloat64m1_t vnext = __riscv_vle64_v_f64m1(nxt + i, vlmax);
                vfloat64m1_t vcur = __riscv_vle64_v_f64m1(cur + i, vlmax);
                vfloat64m1_t vdelta = __riscv_vfsub_vv_f64m1(vnext, vcur, vlmax);
                vdelta = __riscv_vfabs_v_f64m1(vdelta, vlmax);
                vbool64_t m = __riscv_vmfeq_vv_f64m1_b64(vdelta, vdelta, vlmax);
                vdelta = __riscv_vmerge_vvm_f64m1(vdelta, vzero, m, vlmax);
                vmax_full = __riscv_vfmax_vv_f64m1(vmax_full, vdelta, vlmax);
                i += vlmax;
            }

            if (rem) {
                vfloat64m1_t vnext = __riscv_vle64_v_f64m1(nxt + full, vltail);
                vfloat64m1_t vcur = __riscv_vle64_v_f64m1(cur + full, vltail);
                vfloat64m1_t vdelta = __riscv_vfsub_vv_f64m1(vnext, vcur, vltail);
                vdelta = __riscv_vfabs_v_f64m1(vdelta, vltail);
                vbool64_t m = __riscv_vmfeq_vv_f64m1_b64(vdelta, vdelta, vltail);
                vdelta = __riscv_vmerge_vvm_f64m1(vdelta, tzero, m, vltail);
                vmax_tail = __riscv_vfmax_vv_f64m1(vmax_tail, vdelta, vltail);
            }
        }

        vfloat64m1_t red_full = __riscv_vfredmax_vs_f64m1_f64m1(vmax_full, vzero, vlmax);
        double max_delta = __riscv_vfmv_f_s_f64m1_f64(red_full);
        if (rem) {
            vfloat64m1_t red_tail = __riscv_vfredmax_vs_f64m1_f64m1(vmax_tail, tzero, vltail);
            double tail_delta = __riscv_vfmv_f_s_f64m1_f64(red_tail);
            if (tail_delta > max_delta) {
                max_delta = tail_delta;
            }
        }

        if (max_delta <= tolerance) {
            if (next != grid) {
                for (int r = 0; r < rows; r++) {
                    int c = 0;
                    while (c < cols) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                        vfloat64m1_t v = __riscv_vle64_v_f64m1(&next[r][c], vl);
                        __riscv_vse64_v_f64m1(&grid[r][c], v, vl);
                        c += (int)vl;
                    }
                }
            }
            return step;
        }

        {
            double (*tmp)[cols] = current;
            current = next;
            next = tmp;
        }
    }

    if (current != grid) {
        for (int r = 0; r < rows; r++) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                vfloat64m1_t v = __riscv_vle64_v_f64m1(&current[r][c], vl);
                __riscv_vse64_v_f64m1(&grid[r][c], v, vl);
                c += (int)vl;
            }
        }
    }

    return -1;
}

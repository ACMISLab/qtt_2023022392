/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3407
 * Dataset record id: teacher::codenet_814a2b3c6650c626_variant_b::grounded_direct_v1
 * sample_id: codenet_814a2b3c6650c626_variant_b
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
void periodic_neighbor_accumulate(int rows, int cols, const float input[rows][cols], float output[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    unsigned char active[rows][cols];
    int total = rows * cols;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            active[r][c] = 1u;
        }
    }

    for (int step = 2; step * step < total; ++step) {
        int base_r = step / cols;
        int base_c = step - base_r * cols;
        if (active[base_r][base_c]) {
            for (int idx = step + step; idx < total; idx += step) {
                int r = idx / cols;
                int c = idx - r * cols;
                active[r][c] = 0u;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float sum = 0.0f;
            int count = 0;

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
                    if (active[nr][nc]) {
                        sum += input[nr][nc];
                        ++count;
                    }
                }
            }

            output[r][c] = (count > 0) ? (sum / (float)count) : 0.0f;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void periodic_neighbor_accumulate(int rows, int cols, const float input[rows][cols], float output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    unsigned char active[rows][cols];
    int total = rows * cols;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            active[r][c] = 1u;
        }
    }

    for (int step = 2; step * step < total; ++step) {
        int base_r = step / cols;
        int base_c = step - base_r * cols;
        if (active[base_r][base_c]) {
            for (int idx = step + step; idx < total; idx += step) {
                int rr = idx / cols;
                int cc = idx - rr * cols;
                active[rr][cc] = 0u;
            }
        }
    }

    for (int c = 0; c < cols; ++c) {
        float sum = 0.0f;
        int count = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = dr;
            if (nr < 0 || nr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc < 0 || nc >= cols) {
                    continue;
                }
                if (active[nr][nc]) {
                    sum += input[nr][nc];
                    ++count;
                }
            }
        }
        output[0][c] = (count > 0) ? (sum / (float)count) : 0.0f;
    }

    if (rows > 1) {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            float sum = 0.0f;
            int count = 0;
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
                    if (active[nr][nc]) {
                        sum += input[nr][nc];
                        ++count;
                    }
                }
            }
            output[r][c] = (count > 0) ? (sum / (float)count) : 0.0f;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            float sum = 0.0f;
            int count = 0;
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
                    if (active[nr][nc]) {
                        sum += input[nr][nc];
                        ++count;
                    }
                }
            }
            output[r][c] = (count > 0) ? (sum / (float)count) : 0.0f;
        }

        if (cols > 1) {
            int c = cols - 1;
            float sum = 0.0f;
            int count = 0;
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
                    if (active[nr][nc]) {
                        sum += input[nr][nc];
                        ++count;
                    }
                }
            }
            output[r][c] = (count > 0) ? (sum / (float)count) : 0.0f;
        }

        if (cols > 2) {
            float prev_masked[cols];
            float curr_masked[cols];
            float next_masked[cols];
            float prev_count[cols];
            float curr_count[cols];
            float next_count[cols];

            for (int c = 0; c < cols; ++c) {
                if (active[r - 1][c]) {
                    prev_masked[c] = input[r - 1][c];
                    prev_count[c] = 1.0f;
                } else {
                    prev_masked[c] = 0.0f;
                    prev_count[c] = 0.0f;
                }

                if (active[r][c]) {
                    curr_masked[c] = input[r][c];
                    curr_count[c] = 1.0f;
                } else {
                    curr_masked[c] = 0.0f;
                    curr_count[c] = 0.0f;
                }

                if (active[r + 1][c]) {
                    next_masked[c] = input[r + 1][c];
                    next_count[c] = 1.0f;
                } else {
                    next_masked[c] = 0.0f;
                    next_count[c] = 0.0f;
                }
            }

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vfloat32m1_t pm_l = __riscv_vle32_v_f32m1(&prev_masked[c - 1], vl);
                vfloat32m1_t pm_m = __riscv_vle32_v_f32m1(&prev_masked[c], vl);
                vfloat32m1_t pm_r = __riscv_vle32_v_f32m1(&prev_masked[c + 1], vl);
                vfloat32m1_t cm_l = __riscv_vle32_v_f32m1(&curr_masked[c - 1], vl);
                vfloat32m1_t cm_m = __riscv_vle32_v_f32m1(&curr_masked[c], vl);
                vfloat32m1_t cm_r = __riscv_vle32_v_f32m1(&curr_masked[c + 1], vl);
                vfloat32m1_t nm_l = __riscv_vle32_v_f32m1(&next_masked[c - 1], vl);
                vfloat32m1_t nm_m = __riscv_vle32_v_f32m1(&next_masked[c], vl);
                vfloat32m1_t nm_r = __riscv_vle32_v_f32m1(&next_masked[c + 1], vl);

                vfloat32m1_t sumv = __riscv_vfadd_vv_f32m1(pm_l, pm_m, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, pm_r, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, cm_l, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, cm_m, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, cm_r, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, nm_l, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, nm_m, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, nm_r, vl);

                vfloat32m1_t pc_l = __riscv_vle32_v_f32m1(&prev_count[c - 1], vl);
                vfloat32m1_t pc_m = __riscv_vle32_v_f32m1(&prev_count[c], vl);
                vfloat32m1_t pc_r = __riscv_vle32_v_f32m1(&prev_count[c + 1], vl);
                vfloat32m1_t cc_l = __riscv_vle32_v_f32m1(&curr_count[c - 1], vl);
                vfloat32m1_t cc_m = __riscv_vle32_v_f32m1(&curr_count[c], vl);
                vfloat32m1_t cc_r = __riscv_vle32_v_f32m1(&curr_count[c + 1], vl);
                vfloat32m1_t nc_l = __riscv_vle32_v_f32m1(&next_count[c - 1], vl);
                vfloat32m1_t nc_m = __riscv_vle32_v_f32m1(&next_count[c], vl);
                vfloat32m1_t nc_r = __riscv_vle32_v_f32m1(&next_count[c + 1], vl);

                vfloat32m1_t cntv = __riscv_vfadd_vv_f32m1(pc_l, pc_m, vl);
                cntv = __riscv_vfadd_vv_f32m1(cntv, pc_r, vl);
                cntv = __riscv_vfadd_vv_f32m1(cntv, cc_l, vl);
                cntv = __riscv_vfadd_vv_f32m1(cntv, cc_m, vl);
                cntv = __riscv_vfadd_vv_f32m1(cntv, cc_r, vl);
                cntv = __riscv_vfadd_vv_f32m1(cntv, nc_l, vl);
                cntv = __riscv_vfadd_vv_f32m1(cntv, nc_m, vl);
                cntv = __riscv_vfadd_vv_f32m1(cntv, nc_r, vl);

                vbool32_t mcnt = __riscv_vmfgt_vf_f32m1_b32(cntv, 0.0f, vl);
                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t vdiv = __riscv_vfdiv_vv_f32m1(sumv, cntv, vl);
                vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vzero, vdiv, mcnt, vl);
                __riscv_vse32_v_f32m1(&output[r][c], vout, vl);

                c += (int)vl;
            }
        }
    }
}

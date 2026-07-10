/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0479
 * Dataset record id: teacher::codenet_0d90ff16f26944ca_variant_b::grounded_direct_v1
 * sample_id: codenet_0d90ff16f26944ca_variant_b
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
void mark_and_smooth_rows(int rows, int cols, int k, unsigned char marks[rows], const float in[rows][cols], float out[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            out[r][c] = in[r][c];
        }
    }

    if (k >= rows) {
        k = rows - 1;
    }

    for (int i = 1; i <= k; ++i) {
        if (marks[i] == 0) {
            int step = 2 * i;
            long long start = (long long)i * (long long)i;
            if (start >= rows) {
                continue;
            }

            for (int j = (int)start; j < rows; j += step) {
                marks[j] = 1;
                int r0 = (j > 0) ? (j - 1) : j;
                int r1 = (j + 1 < rows) ? (j + 1) : j;

                for (int c = 0; c < cols; ++c) {
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;
                    float sum = 0.0f;
                    int cnt = 0;

                    for (int rr = r0; rr <= r1; ++rr) {
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += in[rr][cc];
                            ++cnt;
                        }
                    }

                    out[j][c] = 0.5f * out[j][c] + 0.5f * (sum / (float)cnt);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_and_smooth_rows(int rows, int cols, int k, unsigned char marks[rows], const float in[rows][cols], float out[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vin = __riscv_vle32_v_f32m1(&in[r][c], vl);
            __riscv_vse32_v_f32m1(&out[r][c], vin, vl);
            c += (int)vl;
        }
    }

    if (k >= rows) {
        k = rows - 1;
    }
    if (k <= 0) {
        return;
    }

    for (int i = 1; i <= k; ++i) {
        if (marks[i] == 0) {
            int step = 2 * i;
            long long start = (long long)i * (long long)i;
            if (start >= rows) {
                continue;
            }

            for (int j = (int)start; j < rows; j += step) {
                marks[j] = 1;
                int r0 = (j > 0) ? (j - 1) : j;
                int r1 = (j + 1 < rows) ? (j + 1) : j;
                int row_cnt = r1 - r0 + 1;

                if (cols == 1) {
                    float sum = 0.0f;
                    for (int rr = r0; rr <= r1; ++rr) {
                        sum += in[rr][0];
                    }
                    out[j][0] = 0.5f * out[j][0] + 0.5f * (sum / (float)row_cnt);
                    continue;
                }

                {
                    float sum0 = 0.0f;
                    for (int rr = r0; rr <= r1; ++rr) {
                        sum0 += in[rr][0];
                        sum0 += in[rr][1];
                    }
                    out[j][0] = 0.5f * out[j][0] + 0.5f * (sum0 / (float)(row_cnt * 2));
                }

                if (cols > 2) {
                    int c = 1;
                    int mid_end = cols - 1;
                    float inv_mid_cnt = 1.0f / (float)(row_cnt * 3);

                    while (c < mid_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(mid_end - c));

                        vfloat32m1_t vleft0 = __riscv_vle32_v_f32m1(&in[r0][c - 1], vl);
                        vfloat32m1_t vmid0 = __riscv_vle32_v_f32m1(&in[r0][c], vl);
                        vfloat32m1_t vright0 = __riscv_vle32_v_f32m1(&in[r0][c + 1], vl);

                        vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(vleft0, vmid0, vl);
                        vsum = __riscv_vfadd_vv_f32m1(vsum, vright0, vl);

                        for (int rr = r0 + 1; rr <= r1; ++rr) {
                            vfloat32m1_t vleft = __riscv_vle32_v_f32m1(&in[rr][c - 1], vl);
                            vfloat32m1_t vmid = __riscv_vle32_v_f32m1(&in[rr][c], vl);
                            vfloat32m1_t vright = __riscv_vle32_v_f32m1(&in[rr][c + 1], vl);

                            vfloat32m1_t vtmp = __riscv_vfadd_vv_f32m1(vleft, vmid, vl);
                            vtmp = __riscv_vfadd_vv_f32m1(vtmp, vright, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);
                        }

                        vfloat32m1_t vold = __riscv_vle32_v_f32m1(&out[j][c], vl);
                        vfloat32m1_t vacc = __riscv_vfmul_vf_f32m1(vold, 0.5f, vl);
                        vfloat32m1_t vavg = __riscv_vfmul_vf_f32m1(vsum, inv_mid_cnt, vl);
                        vfloat32m1_t vnew = __riscv_vfmacc_vf_f32m1(vacc, 0.5f, vavg, vl);

                        __riscv_vse32_v_f32m1(&out[j][c], vnew, vl);
                        c += (int)vl;
                    }
                }

                {
                    int c_last = cols - 1;
                    float sum1 = 0.0f;
                    for (int rr = r0; rr <= r1; ++rr) {
                        sum1 += in[rr][c_last - 1];
                        sum1 += in[rr][c_last];
                    }
                    out[j][c_last] = 0.5f * out[j][c_last] + 0.5f * (sum1 / (float)(row_cnt * 2));
                }
            }
        }
    }
}

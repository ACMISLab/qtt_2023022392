/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0558
 * Dataset record id: teacher::codenet_1302c63b70bdf487_variant_b::grounded_direct_v1
 * sample_id: codenet_1302c63b70bdf487_variant_b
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
void sieve_pattern_block_filter(int rows, int cols, const float src[rows][cols], float dst[rows][cols], unsigned char vis[rows])
{
    int r, c, i, j, block;

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            dst[r][c] = src[r][c];
        }
    }

    for (i = 2; i < rows; ++i) {
        if (vis[i] == 0) {
            if (i > rows / i) {
                continue;
            }

            for (j = i * i; j < rows; j += i) {
                vis[j] = 1;

                for (block = 0; block < cols; block += 8) {
                    int end = block + 8;
                    if (end > cols) {
                        end = cols;
                    }

                    for (c = block; c < end; ++c) {
                        float acc = src[j][c];
                        if (j > 0) {
                            acc += src[j - 1][c];
                        }
                        if (j + 1 < rows) {
                            acc += src[j + 1][c];
                        }
                        if (c > 0) {
                            acc += src[j][c - 1];
                        }
                        if (c + 1 < cols) {
                            acc += src[j][c + 1];
                        }
                        dst[j][c] = 0.2f * acc;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_pattern_block_filter(int rows, int cols, const float src[rows][cols], float dst[rows][cols], unsigned char vis[rows])
{
    int r, i, j;

    for (r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(&src[r][c], vl);
            __riscv_vse32_v_f32m1(&dst[r][c], v, vl);
            c += (int)vl;
        }
    }

    for (i = 2; i < rows; ++i) {
        if (vis[i] == 0) {
            if (i > rows / i) {
                continue;
            }

            for (j = i * i; j < rows; j += i) {
                vis[j] = 1;

                if (cols <= 0) {
                    continue;
                }

                {
                    const float *row = src[j];
                    const float *row_up = src[j - 1];
                    float *out = dst[j];

                    if (j + 1 < rows) {
                        const float *row_down = src[j + 1];

                        {
                            float acc0 = row[0] + row_up[0] + row_down[0];
                            if (cols > 1) {
                                acc0 += row[1];
                            }
                            out[0] = 0.2f * acc0;
                        }

                        {
                            int c = 1;
                            int interior_end = cols - 1;
                            while (c < interior_end) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                                vfloat32m1_t vacc = __riscv_vle32_v_f32m1(&row[c], vl);
                                vfloat32m1_t vup = __riscv_vle32_v_f32m1(&row_up[c], vl);
                                vfloat32m1_t vdown = __riscv_vle32_v_f32m1(&row_down[c], vl);
                                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(&row[c - 1], vl);
                                vfloat32m1_t vright = __riscv_vle32_v_f32m1(&row[c + 1], vl);
                                vacc = __riscv_vfadd_vv_f32m1(vacc, vup, vl);
                                vacc = __riscv_vfadd_vv_f32m1(vacc, vdown, vl);

                                vacc = __riscv_vfadd_vv_f32m1(vacc, vleft, vl);
                                vacc = __riscv_vfadd_vv_f32m1(vacc, vright, vl);
                                vacc = __riscv_vfmul_vf_f32m1(vacc, 0.2f, vl);
                                __riscv_vse32_v_f32m1(&out[c], vacc, vl);

                                c += (int)vl;
                            }
                        }

                        if (cols > 1) {
                            int last = cols - 1;
                            float accl = row[last] + row_up[last] + row_down[last] + row[last - 1];
                            out[last] = 0.2f * accl;
                        }
                    } else {
                        {
                            float acc0 = row[0] + row_up[0];
                            if (cols > 1) {
                                acc0 += row[1];
                            }
                            out[0] = 0.2f * acc0;
                        }

                        {
                            int c = 1;
                            int interior_end = cols - 1;
                            while (c < interior_end) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                                vfloat32m1_t vacc = __riscv_vle32_v_f32m1(&row[c], vl);
                                vfloat32m1_t vup = __riscv_vle32_v_f32m1(&row_up[c], vl);
                                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(&row[c - 1], vl);
                                vfloat32m1_t vright = __riscv_vle32_v_f32m1(&row[c + 1], vl);
                                vacc = __riscv_vfadd_vv_f32m1(vacc, vup, vl);
                                vacc = __riscv_vfadd_vv_f32m1(vacc, vleft, vl);
                                vacc = __riscv_vfadd_vv_f32m1(vacc, vright, vl);
                                vacc = __riscv_vfmul_vf_f32m1(vacc, 0.2f, vl);
                                __riscv_vse32_v_f32m1(&out[c], vacc, vl);
                                c += (int)vl;
                            }
                        }

                        if (cols > 1) {
                            int last = cols - 1;
                            float accl = row[last] + row_up[last] + row[last - 1];
                            out[last] = 0.2f * accl;
                        }
                    }
                }
            }
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4705
 * Dataset record id: teacher::codenet_b6605a27ecf291c3_variant_b::grounded_direct_v1
 * sample_id: codenet_b6605a27ecf291c3_variant_b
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
void blocked_four_neighbor_diffuse(int rows, int cols,
                                   const float input[rows][cols],
                                   float output[rows][cols],
                                   float scratch[rows][cols],
                                   int steps,
                                   int block_size) {
    int r, c, br, bc, step;

    if (block_size < 1) {
        block_size = 1;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            output[r][c] = input[r][c];
        }
    }

    for (step = 0; step < steps; ++step) {
        for (br = 0; br < rows; br += block_size) {
            int r_end = br + block_size;
            if (r_end > rows) {
                r_end = rows;
            }

            for (bc = 0; bc < cols; bc += block_size) {
                int c_end = bc + block_size;
                if (c_end > cols) {
                    c_end = cols;
                }

                for (r = br; r < r_end; ++r) {
                    for (c = bc; c < c_end; ++c) {
                        float sum = output[r][c] * 0.50f;
                        float weight = 0.50f;

                        if (r > 0) {
                            sum += output[r - 1][c] * 0.125f;
                            weight += 0.125f;
                        }
                        if (r + 1 < rows) {
                            sum += output[r + 1][c] * 0.125f;
                            weight += 0.125f;
                        }
                        if (c > 0) {
                            sum += output[r][c - 1] * 0.125f;
                            weight += 0.125f;
                        }
                        if (c + 1 < cols) {
                            sum += output[r][c + 1] * 0.125f;
                            weight += 0.125f;
                        }

                        scratch[r][c] = sum / weight;
                    }
                }
            }
        }

        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                output[r][c] = scratch[r][c];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_four_neighbor_diffuse(int rows, int cols, const float input[rows][cols], float output[rows][cols], float scratch[rows][cols], int steps, int block_size)
{
    int r, c, br, bc, step;

    if (block_size < 1) {
        block_size = 1;
    }

    for (r = 0; r < rows; ++r) {
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vin = __riscv_vle32_v_f32m1(&input[r][c], vl);
            __riscv_vse32_v_f32m1(&output[r][c], vin, vl);
            c += (int)vl;
        }
    }

    for (step = 0; step < steps; ++step) {
        for (br = 0; br < rows; br += block_size) {
            int r_end = br + block_size;
            if (r_end > rows) {
                r_end = rows;
            }

            for (bc = 0; bc < cols; bc += block_size) {
                int c_end = bc + block_size;
                if (c_end > cols) {
                    c_end = cols;
                }

                for (r = br; r < r_end; ++r) {
                    int has_up = (r > 0);
                    int has_down = (r + 1 < rows);
                    int interior_start = bc < 1 ? 1 : bc;
                    int interior_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                    for (c = bc; c < interior_start; ++c) {
                        float sum = output[r][c] * 0.50f;
                        float weight = 0.50f;

                        if (has_up) {
                            sum += output[r - 1][c] * 0.125f;
                            weight += 0.125f;
                        }
                        if (has_down) {
                            sum += output[r + 1][c] * 0.125f;
                            weight += 0.125f;
                        }
                        if (c > 0) {
                            sum += output[r][c - 1] * 0.125f;
                            weight += 0.125f;
                        }
                        if (c + 1 < cols) {
                            sum += output[r][c + 1] * 0.125f;
                            weight += 0.125f;
                        }

                        scratch[r][c] = sum / weight;
                    }

                    if (interior_start < interior_end) {
                        c = interior_start;
                        if (has_up && has_down) {
                            while (c < interior_end) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                                vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(&output[r][c], vl);
                                vfloat32m1_t vsum = __riscv_vfmul_vf_f32m1(vcenter, 0.50f, vl);

                                vfloat32m1_t vup = __riscv_vle32_v_f32m1(&output[r - 1][c], vl);
                                vfloat32m1_t vdown = __riscv_vle32_v_f32m1(&output[r + 1][c], vl);
                                vsum = __riscv_vfmacc_vf_f32m1(vsum, 0.125f, vup, vl);
                                vsum = __riscv_vfmacc_vf_f32m1(vsum, 0.125f, vdown, vl);

                                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(&output[r][c - 1], vl);
                                vfloat32m1_t vright = __riscv_vle32_v_f32m1(&output[r][c + 1], vl);
                                vsum = __riscv_vfmacc_vf_f32m1(vsum, 0.125f, vleft, vl);
                                vsum = __riscv_vfmacc_vf_f32m1(vsum, 0.125f, vright, vl);

                                __riscv_vse32_v_f32m1(&scratch[r][c], vsum, vl);
                                c += (int)vl;
                            }
                        } else if (has_up) {
                            float inv_row_weight = 1.0f / 0.875f;
                            while (c < interior_end) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                                vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(&output[r][c], vl);
                                vfloat32m1_t vsum = __riscv_vfmul_vf_f32m1(vcenter, 0.50f, vl);

                                vfloat32m1_t vup = __riscv_vle32_v_f32m1(&output[r - 1][c], vl);
                                vsum = __riscv_vfmacc_vf_f32m1(vsum, 0.125f, vup, vl);

                                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(&output[r][c - 1], vl);
                                vfloat32m1_t vright = __riscv_vle32_v_f32m1(&output[r][c + 1], vl);
                                vsum = __riscv_vfmacc_vf_f32m1(vsum, 0.125f, vleft, vl);
                                vsum = __riscv_vfmacc_vf_f32m1(vsum, 0.125f, vright, vl);

                                vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vsum, inv_row_weight, vl);
                                __riscv_vse32_v_f32m1(&scratch[r][c], vout, vl);
                                c += (int)vl;
                            }
                        } else if (has_down) {
                            float inv_row_weight = 1.0f / 0.875f;
                            while (c < interior_end) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                                vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(&output[r][c], vl);
                                vfloat32m1_t vsum = __riscv_vfmul_vf_f32m1(vcenter, 0.50f, vl);

                                vfloat32m1_t vdown = __riscv_vle32_v_f32m1(&output[r + 1][c], vl);
                                vsum = __riscv_vfmacc_vf_f32m1(vsum, 0.125f, vdown, vl);

                                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(&output[r][c - 1], vl);
                                vfloat32m1_t vright = __riscv_vle32_v_f32m1(&output[r][c + 1], vl);
                                vsum = __riscv_vfmacc_vf_f32m1(vsum, 0.125f, vleft, vl);
                                vsum = __riscv_vfmacc_vf_f32m1(vsum, 0.125f, vright, vl);

                                vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vsum, inv_row_weight, vl);
                                __riscv_vse32_v_f32m1(&scratch[r][c], vout, vl);
                                c += (int)vl;
                            }
                        } else {
                            float inv_row_weight = 1.0f / 0.75f;
                            while (c < interior_end) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                                vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(&output[r][c], vl);
                                vfloat32m1_t vsum = __riscv_vfmul_vf_f32m1(vcenter, 0.50f, vl);

                                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(&output[r][c - 1], vl);
                                vfloat32m1_t vright = __riscv_vle32_v_f32m1(&output[r][c + 1], vl);
                                vsum = __riscv_vfmacc_vf_f32m1(vsum, 0.125f, vleft, vl);
                                vsum = __riscv_vfmacc_vf_f32m1(vsum, 0.125f, vright, vl);

                                vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vsum, inv_row_weight, vl);
                                __riscv_vse32_v_f32m1(&scratch[r][c], vout, vl);
                                c += (int)vl;
                            }
                        }
                    }

                    for (c = interior_end; c < c_end; ++c) {
                        float sum = output[r][c] * 0.50f;
                        float weight = 0.50f;

                        if (has_up) {
                            sum += output[r - 1][c] * 0.125f;
                            weight += 0.125f;
                        }
                        if (has_down) {
                            sum += output[r + 1][c] * 0.125f;
                            weight += 0.125f;
                        }
                        if (c > 0) {
                            sum += output[r][c - 1] * 0.125f;
                            weight += 0.125f;
                        }
                        if (c + 1 < cols) {
                            sum += output[r][c + 1] * 0.125f;
                            weight += 0.125f;
                        }

                        scratch[r][c] = sum / weight;
                    }
                }
            }
        }

        for (r = 0; r < rows; ++r) {
            c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(&scratch[r][c], vl);
                __riscv_vse32_v_f32m1(&output[r][c], v, vl);
                c += (int)vl;
            }
        }
    }
}

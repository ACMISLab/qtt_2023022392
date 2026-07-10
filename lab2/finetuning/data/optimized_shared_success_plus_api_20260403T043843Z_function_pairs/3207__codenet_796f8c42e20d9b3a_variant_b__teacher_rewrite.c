/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3207
 * Dataset record id: teacher::codenet_796f8c42e20d9b3a_variant_b::grounded_direct_v1
 * sample_id: codenet_796f8c42e20d9b3a_variant_b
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
void blocked_neighbor_accumulate(const float *src, float *dst, int rows, int cols, int block_h, int block_w) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (block_h <= 0) {
        block_h = 1;
    }
    if (block_w <= 0) {
        block_w = 1;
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
                    float acc = src[r * cols + c] * 2.0f;
                    int count = 2;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (dc == 0 && dr == 0) {
                                continue;
                            }
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            acc += src[rr * cols + cc];
                            count += 1;
                        }
                    }

                    dst[r * cols + c] = acc / (float)count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighbor_accumulate(const float *src, float *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (block_h <= 0) {
        block_h = 1;
    }
    if (block_w <= 0) {
        block_w = 1;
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
                if (r > 0 && r < rows - 1 && cols > 2) {
                    int vec_start = bc < 1 ? 1 : bc;
                    int vec_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                    for (int c = bc; c < vec_start; ++c) {
                        float acc = src[r * cols + c] * 2.0f;
                        int count = 2;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (dc == 0 && dr == 0) {
                                    continue;
                                }
                                if (cc < 0 || cc >= cols) {
                                    continue;
                                }
                                acc += src[rr * cols + cc];
                                count += 1;
                            }
                        }
                        dst[r * cols + c] = acc / (float)count;
                    }

                    int c = vec_start;
                    const float *row_up = src + (r - 1) * cols;
                    const float *row_mid = src + r * cols;
                    const float *row_dn = src + (r + 1) * cols;
                    float *row_out = dst + r * cols;

                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                        vfloat32m1_t v_mid = __riscv_vle32_v_f32m1(row_mid + c, vl);
                        vfloat32m1_t acc = __riscv_vfmul_vf_f32m1(v_mid, 2.0f, vl);

                        vfloat32m1_t v_up_l = __riscv_vle32_v_f32m1(row_up + c - 1, vl);
                        vfloat32m1_t v_up_c = __riscv_vle32_v_f32m1(row_up + c, vl);
                        vfloat32m1_t v_up_r = __riscv_vle32_v_f32m1(row_up + c + 1, vl);
                        vfloat32m1_t v_md_l = __riscv_vle32_v_f32m1(row_mid + c - 1, vl);
                        vfloat32m1_t v_md_r = __riscv_vle32_v_f32m1(row_mid + c + 1, vl);
                        vfloat32m1_t v_dn_l = __riscv_vle32_v_f32m1(row_dn + c - 1, vl);
                        vfloat32m1_t v_dn_c = __riscv_vle32_v_f32m1(row_dn + c, vl);
                        vfloat32m1_t v_dn_r = __riscv_vle32_v_f32m1(row_dn + c + 1, vl);

                        acc = __riscv_vfadd_vv_f32m1(acc, v_up_l, vl);
                        acc = __riscv_vfadd_vv_f32m1(acc, v_up_c, vl);
                        acc = __riscv_vfadd_vv_f32m1(acc, v_up_r, vl);
                        acc = __riscv_vfadd_vv_f32m1(acc, v_md_l, vl);
                        acc = __riscv_vfadd_vv_f32m1(acc, v_md_r, vl);
                        acc = __riscv_vfadd_vv_f32m1(acc, v_dn_l, vl);
                        acc = __riscv_vfadd_vv_f32m1(acc, v_dn_c, vl);
                        acc = __riscv_vfadd_vv_f32m1(acc, v_dn_r, vl);

                        acc = __riscv_vfmul_vf_f32m1(acc, 0.1f, vl);
                        __riscv_vse32_v_f32m1(row_out + c, acc, vl);
                        c += (int)vl;
                    }

                    for (int cc = vec_end; cc < c_end; ++cc) {
                        float acc = src[r * cols + cc] * 2.0f;
                        int count = 2;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            for (int dc = -1; dc <= 1; ++dc) {
                                int ccc = cc + dc;
                                if (dc == 0 && dr == 0) {
                                    continue;
                                }
                                if (ccc < 0 || ccc >= cols) {
                                    continue;
                                }
                                acc += src[rr * cols + ccc];
                                count += 1;
                            }
                        }
                        dst[r * cols + cc] = acc / (float)count;
                    }
                } else {
                    for (int c = bc; c < c_end; ++c) {
                        float acc = src[r * cols + c] * 2.0f;
                        int count = 2;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (dc == 0 && dr == 0) {
                                    continue;
                                }
                                if (cc < 0 || cc >= cols) {
                                    continue;
                                }
                                acc += src[rr * cols + cc];
                                count += 1;
                            }
                        }
                        dst[r * cols + c] = acc / (float)count;
                    }
                }
            }
        }
    }
}

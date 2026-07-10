/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1972
 * Dataset record id: teacher::codenet_4744197ddeee4be0_variant_b::grounded_direct_v1
 * sample_id: codenet_4744197ddeee4be0_variant_b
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
void block_stencil_smooth(int h, int w, const float in[h][w], float out[h][w], int block_h, int block_w) {
    if (h <= 0 || w <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int br = 0; br < h; br += block_h) {
        int r_end = br + block_h;
        if (r_end > h) {
            r_end = h;
        }

        for (int bc = 0; bc < w; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > w) {
                c_end = w;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    float acc = in[r][c] * 0.40f;
                    float norm = 0.40f;

                    if (r > 0) {
                        acc += in[r - 1][c] * 0.12f;
                        norm += 0.12f;
                    }
                    if (r + 1 < h) {
                        acc += in[r + 1][c] * 0.12f;
                        norm += 0.12f;
                    }
                    if (c > 0) {
                        acc += in[r][c - 1] * 0.12f;
                        norm += 0.12f;
                    }
                    if (c + 1 < w) {
                        acc += in[r][c + 1] * 0.12f;
                        norm += 0.12f;
                    }

                    if (r > 0 && c > 0) {
                        acc += in[r - 1][c - 1] * 0.03f;
                        norm += 0.03f;
                    }
                    if (r > 0 && c + 1 < w) {
                        acc += in[r - 1][c + 1] * 0.03f;
                        norm += 0.03f;
                    }
                    if (r + 1 < h && c > 0) {
                        acc += in[r + 1][c - 1] * 0.03f;
                        norm += 0.03f;
                    }
                    if (r + 1 < h && c + 1 < w) {
                        acc += in[r + 1][c + 1] * 0.03f;
                        norm += 0.03f;
                    }

                    out[r][c] = acc / norm;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_stencil_smooth(int h, int w, const float in[h][w], float out[h][w], int block_h, int block_w)
{
    if (h <= 0 || w <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int br = 0; br < h; br += block_h) {
        int r_end = br + block_h;
        if (r_end > h) {
            r_end = h;
        }

        for (int bc = 0; bc < w; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > w) {
                c_end = w;
            }

            for (int r = br; r < r_end; ++r) {
                const float *row = in[r];
                const float *row_up = (r > 0) ? in[r - 1] : (const float *)0;
                const float *row_dn = (r + 1 < h) ? in[r + 1] : (const float *)0;
                float *out_row = out[r];

                int vec_start = bc < 1 ? 1 : bc;
                int vec_end = c_end > (w - 1) ? (w - 1) : c_end;

                if (vec_start < vec_end) {
                    float norm = 0.64f;
                    if (row_up) {
                        norm += 0.18f;
                    }
                    if (row_dn) {
                        norm += 0.18f;
                    }
                    float inv_norm = 1.0f / norm;

                    int c = vec_start;
                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                        vfloat32m1_t v_center = __riscv_vle32_v_f32m1(&row[c], vl);
                        vfloat32m1_t v_left = __riscv_vle32_v_f32m1(&row[c - 1], vl);
                        vfloat32m1_t v_right = __riscv_vle32_v_f32m1(&row[c + 1], vl);

                        vfloat32m1_t v_acc = __riscv_vfmul_vf_f32m1(v_center, 0.40f, vl);
                        v_acc = __riscv_vfmacc_vf_f32m1(v_acc, 0.12f, v_left, vl);
                        v_acc = __riscv_vfmacc_vf_f32m1(v_acc, 0.12f, v_right, vl);

                        if (row_up) {
                            vfloat32m1_t v_up = __riscv_vle32_v_f32m1(&row_up[c], vl);
                            vfloat32m1_t v_ul = __riscv_vle32_v_f32m1(&row_up[c - 1], vl);
                            vfloat32m1_t v_ur = __riscv_vle32_v_f32m1(&row_up[c + 1], vl);
                            v_acc = __riscv_vfmacc_vf_f32m1(v_acc, 0.12f, v_up, vl);
                            v_acc = __riscv_vfmacc_vf_f32m1(v_acc, 0.03f, v_ul, vl);
                            v_acc = __riscv_vfmacc_vf_f32m1(v_acc, 0.03f, v_ur, vl);
                        }

                        if (row_dn) {
                            vfloat32m1_t v_dn = __riscv_vle32_v_f32m1(&row_dn[c], vl);
                            vfloat32m1_t v_dl = __riscv_vle32_v_f32m1(&row_dn[c - 1], vl);
                            vfloat32m1_t v_dr = __riscv_vle32_v_f32m1(&row_dn[c + 1], vl);
                            v_acc = __riscv_vfmacc_vf_f32m1(v_acc, 0.12f, v_dn, vl);
                            v_acc = __riscv_vfmacc_vf_f32m1(v_acc, 0.03f, v_dl, vl);
                            v_acc = __riscv_vfmacc_vf_f32m1(v_acc, 0.03f, v_dr, vl);
                        }

                        v_acc = __riscv_vfmul_vf_f32m1(v_acc, inv_norm, vl);
                        __riscv_vse32_v_f32m1(&out_row[c], v_acc, vl);
                        c += (int)vl;
                    }
                }

                if (bc <= 0 && 0 < c_end) {
                    int c = 0;
                    float acc = row[c] * 0.40f;
                    float norm = 0.40f;

                    if (r > 0) {
                        acc += in[r - 1][c] * 0.12f;
                        norm += 0.12f;
                    }
                    if (r + 1 < h) {
                        acc += in[r + 1][c] * 0.12f;
                        norm += 0.12f;
                    }
                    if (c + 1 < w) {
                        acc += row[c + 1] * 0.12f;
                        norm += 0.12f;
                    }

                    if (r > 0 && c + 1 < w) {
                        acc += in[r - 1][c + 1] * 0.03f;
                        norm += 0.03f;
                    }
                    if (r + 1 < h && c + 1 < w) {
                        acc += in[r + 1][c + 1] * 0.03f;
                        norm += 0.03f;
                    }

                    out_row[c] = acc / norm;
                }

                if (w - 1 >= bc && w - 1 < c_end && w - 1 != 0) {
                    int c = w - 1;
                    float acc = row[c] * 0.40f;
                    float norm = 0.40f;

                    if (r > 0) {
                        acc += in[r - 1][c] * 0.12f;
                        norm += 0.12f;
                    }
                    if (r + 1 < h) {
                        acc += in[r + 1][c] * 0.12f;
                        norm += 0.12f;
                    }
                    if (c > 0) {
                        acc += row[c - 1] * 0.12f;
                        norm += 0.12f;
                    }

                    if (r > 0 && c > 0) {
                        acc += in[r - 1][c - 1] * 0.03f;
                        norm += 0.03f;
                    }
                    if (r + 1 < h && c > 0) {
                        acc += in[r + 1][c - 1] * 0.03f;
                        norm += 0.03f;
                    }

                    out_row[c] = acc / norm;
                }
            }
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3404
 * Dataset record id: teacher::codenet_813b81c59d170c50_variant_b::grounded_direct_v1
 * sample_id: codenet_813b81c59d170c50_variant_b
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
void smooth_matrix_blocked(const float *src, float *dst, int rows, int cols, int stride, int tile) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }
    if (tile <= 0) {
        tile = 16;
    }

    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int idx = r * stride + c;
                    float sum = src[idx];
                    int count = 1;

                    if (r > 0) {
                        sum += src[(r - 1) * stride + c];
                        ++count;
                    }
                    if (r + 1 < rows) {
                        sum += src[(r + 1) * stride + c];
                        ++count;
                    }
                    if (c > 0) {
                        sum += src[r * stride + (c - 1)];
                        ++count;
                    }
                    if (c + 1 < cols) {
                        sum += src[r * stride + (c + 1)];
                        ++count;
                    }

                    dst[idx] = sum / (float)count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_matrix_blocked(const float *src, float *dst, int rows, int cols, int stride, int tile)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }
    if (tile <= 0) {
        tile = 16;
    }

    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                const float *row = src + (int64_t)r * stride;
                float *out = dst + (int64_t)r * stride;
                int c = bc;

                while (c < c_end && (c == 0 || c + 1 >= cols)) {
                    float sum = row[c];
                    int count = 1;
                    if (r > 0) {
                        sum += src[(int64_t)(r - 1) * stride + c];
                        ++count;
                    }
                    if (r + 1 < rows) {
                        sum += src[(int64_t)(r + 1) * stride + c];
                        ++count;
                    }
                    if (c > 0) {
                        sum += row[c - 1];
                        ++count;
                    }
                    if (c + 1 < cols) {
                        sum += row[c + 1];
                        ++count;
                    }
                    out[c] = sum / (float)count;
                    ++c;
                }

                int interior_end = c_end;
                if (interior_end > cols - 1) {
                    interior_end = cols - 1;
                }

                if (c < interior_end) {
                    const float *up_row = (r > 0) ? (src + (int64_t)(r - 1) * stride) : 0;
                    const float *down_row = (r + 1 < rows) ? (src + (int64_t)(r + 1) * stride) : 0;

                    if (up_row && down_row) {
                        const float inv_count = 0.2f;
                        while (c < interior_end) {
                            size_t vl = __riscv_vsetvl_e32m4((size_t)(interior_end - c));
                            vfloat32m4_t vcenter = __riscv_vle32_v_f32m4(row + c, vl);
                            vfloat32m4_t vleft = __riscv_vle32_v_f32m4(row + c - 1, vl);
                            vfloat32m4_t vright = __riscv_vle32_v_f32m4(row + c + 1, vl);
                            vfloat32m4_t vup = __riscv_vle32_v_f32m4(up_row + c, vl);
                            vfloat32m4_t vdown = __riscv_vle32_v_f32m4(down_row + c, vl);

                            vfloat32m4_t vsum = __riscv_vfadd_vv_f32m4(vcenter, vleft, vl);
                            vsum = __riscv_vfadd_vv_f32m4(vsum, vright, vl);
                            vsum = __riscv_vfadd_vv_f32m4(vsum, vup, vl);
                            vsum = __riscv_vfadd_vv_f32m4(vsum, vdown, vl);

                            vsum = __riscv_vfmul_vf_f32m4(vsum, inv_count, vl);
                            __riscv_vse32_v_f32m4(out + c, vsum, vl);
                            c += (int)vl;
                        }
                    } else if (up_row) {
                        const float inv_count = 0.25f;
                        while (c < interior_end) {
                            size_t vl = __riscv_vsetvl_e32m4((size_t)(interior_end - c));
                            vfloat32m4_t vcenter = __riscv_vle32_v_f32m4(row + c, vl);
                            vfloat32m4_t vleft = __riscv_vle32_v_f32m4(row + c - 1, vl);
                            vfloat32m4_t vright = __riscv_vle32_v_f32m4(row + c + 1, vl);
                            vfloat32m4_t vup = __riscv_vle32_v_f32m4(up_row + c, vl);

                            vfloat32m4_t vsum = __riscv_vfadd_vv_f32m4(vcenter, vleft, vl);
                            vsum = __riscv_vfadd_vv_f32m4(vsum, vright, vl);
                            vsum = __riscv_vfadd_vv_f32m4(vsum, vup, vl);

                            vsum = __riscv_vfmul_vf_f32m4(vsum, inv_count, vl);
                            __riscv_vse32_v_f32m4(out + c, vsum, vl);
                            c += (int)vl;
                        }
                    } else if (down_row) {
                        const float inv_count = 0.25f;
                        while (c < interior_end) {
                            size_t vl = __riscv_vsetvl_e32m4((size_t)(interior_end - c));
                            vfloat32m4_t vcenter = __riscv_vle32_v_f32m4(row + c, vl);
                            vfloat32m4_t vleft = __riscv_vle32_v_f32m4(row + c - 1, vl);
                            vfloat32m4_t vright = __riscv_vle32_v_f32m4(row + c + 1, vl);
                            vfloat32m4_t vdown = __riscv_vle32_v_f32m4(down_row + c, vl);

                            vfloat32m4_t vsum = __riscv_vfadd_vv_f32m4(vcenter, vleft, vl);
                            vsum = __riscv_vfadd_vv_f32m4(vsum, vright, vl);
                            vsum = __riscv_vfadd_vv_f32m4(vsum, vdown, vl);

                            vsum = __riscv_vfmul_vf_f32m4(vsum, inv_count, vl);
                            __riscv_vse32_v_f32m4(out + c, vsum, vl);
                            c += (int)vl;
                        }
                    } else {
                        const float inv_count = 0.3333333333333333f;
                        while (c < interior_end) {
                            size_t vl = __riscv_vsetvl_e32m4((size_t)(interior_end - c));
                            vfloat32m4_t vcenter = __riscv_vle32_v_f32m4(row + c, vl);
                            vfloat32m4_t vleft = __riscv_vle32_v_f32m4(row + c - 1, vl);
                            vfloat32m4_t vright = __riscv_vle32_v_f32m4(row + c + 1, vl);

                            vfloat32m4_t vsum = __riscv_vfadd_vv_f32m4(vcenter, vleft, vl);
                            vsum = __riscv_vfadd_vv_f32m4(vsum, vright, vl);

                            vsum = __riscv_vfmul_vf_f32m4(vsum, inv_count, vl);
                            __riscv_vse32_v_f32m4(out + c, vsum, vl);
                            c += (int)vl;
                        }
                    }
                }

                while (c < c_end) {
                    float sum = row[c];
                    int count = 1;
                    if (r > 0) {
                        sum += src[(int64_t)(r - 1) * stride + c];
                        ++count;
                    }
                    if (r + 1 < rows) {
                        sum += src[(int64_t)(r + 1) * stride + c];
                        ++count;
                    }
                    if (c > 0) {
                        sum += row[c - 1];
                        ++count;
                    }
                    if (c + 1 < cols) {
                        sum += row[c + 1];
                        ++count;
                    }
                    out[c] = sum / (float)count;
                    ++c;
                }
            }
        }
    }
}

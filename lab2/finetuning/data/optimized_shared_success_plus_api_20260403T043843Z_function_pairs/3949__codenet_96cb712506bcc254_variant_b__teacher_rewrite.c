/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3949
 * Dataset record id: teacher::codenet_96cb712506bcc254_variant_b::grounded_direct_v1
 * sample_id: codenet_96cb712506bcc254_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void tiled_wrap_box_filter(const float *in, float *out, int rows, int cols, int radius, int tile) {
    if (!in || !out || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }
    if (tile <= 0) {
        tile = 8;
    }

    int br = 0;
    while (br < rows) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    float sum = 0.0f;
                    int count = 0;

                    int dr = -radius;
                    while (dr <= radius) {
                        int rr = r + dr;
                        while (rr < 0) {
                            rr += rows;
                        }
                        while (rr >= rows) {
                            rr -= rows;
                        }

                        int dc = -radius;
                        while (dc <= radius) {
                            int cc = c + dc;
                            while (cc < 0) {
                                cc += cols;
                            }
                            while (cc >= cols) {
                                cc -= cols;
                            }

                            sum += in[rr * cols + cc];
                            count++;
                            dc++;
                        }
                        dr++;
                    }

                    out[r * cols + c] = sum / (float)count;
                    c++;
                }
                r++;
            }

            bc += tile;
        }

        br += tile;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_wrap_box_filter(const float *in, float *out, int rows, int cols, int radius, int tile)
{
    if (!in || !out || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }
    if (tile <= 0) {
        tile = 8;
    }

    int span = radius * 2 + 1;
    int count = span * span;
    float inv_count = 1.0f / (float)count;

    int br = 0;
    while (br < rows) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vfloat32m1_t sumv = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

                    int dr = -radius;
                    while (dr <= radius) {
                        int rr = r + dr;
                        rr %= rows;
                        if (rr < 0) {
                            rr += rows;
                        }
                        const float *row_ptr = in + (size_t)rr * (size_t)cols;

                        int dc = -radius;
                        while (dc <= radius) {
                            int cc0 = c + dc;
                            vfloat32m1_t curv;

                            if (cc0 >= 0 && cc0 + (int)vl <= cols) {
                                curv = __riscv_vle32_v_f32m1(row_ptr + cc0, vl);
                            } else {
                                vint32m1_t idx =
                                    __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vid), cc0, vl);
                                vint32m1_t col = __riscv_vrem_vx_i32m1(idx, cols, vl);
                                vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(col, 0, vl);
                                col = __riscv_vadd_vx_i32m1_m(neg, col, cols, vl);
                                vuint32m1_t off =
                                    __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(col), 4, vl);
                                curv = __riscv_vloxei32_v_f32m1(row_ptr, off, vl);
                            }

                            sumv = __riscv_vfadd_vv_f32m1(sumv, curv, vl);
                            dc++;
                        }
                        dr++;
                    }

                    vfloat32m1_t avgv = __riscv_vfmul_vf_f32m1(sumv, inv_count, vl);
                    __riscv_vse32_v_f32m1(out + r * cols + c, avgv, vl);

                    c += (int)vl;
                }
                r++;
            }

            bc += tile;
        }

        br += tile;
    }
}

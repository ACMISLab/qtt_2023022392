/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4644
 * Dataset record id: teacher::codenet_b390511671301304_variant_b::grounded_direct_v1
 * sample_id: codenet_b390511671301304_variant_b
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
int build_wavefront_block_features(const float *in, float *out, int rows, int cols, int block_rows, int block_cols)
{
    if (in == 0 || out == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    int o = 0;
    for (int br = 0; br < rows; br += block_rows) {
        int bh = rows - br;
        if (bh > block_rows) {
            bh = block_rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int bw = cols - bc;
            if (bw > block_cols) {
                bw = block_cols;
            }

            float acc = 0.0f;
            int d = 0;
            int diag_count = bh + bw - 1;

            while (d < diag_count) {
                int r_min = d - (bw - 1);
                if (r_min < 0) {
                    r_min = 0;
                }

                int r_max = d;
                if (r_max >= bh) {
                    r_max = bh - 1;
                }

                if ((d & 1) == 0) {
                    for (int r = r_max; r >= r_min; --r) {
                        int c = d - r;
                        int gr = br + r;
                        int gc = bc + c;
                        int idx = gr * cols + gc;

                        float s = in[idx];
                        if (gr > 0) {
                            s += in[(gr - 1) * cols + gc];
                        }
                        if (gr + 1 < rows) {
                            s += in[(gr + 1) * cols + gc];
                        }
                        if (gc > 0) {
                            s += in[gr * cols + (gc - 1)];
                        }
                        if (gc + 1 < cols) {
                            s += in[gr * cols + (gc + 1)];
                        }

                        acc += s;
                    }
                } else {
                    for (int r = r_min; r <= r_max; ++r) {
                        int c = d - r;
                        int gr = br + r;
                        int gc = bc + c;
                        int idx = gr * cols + gc;

                        float s = in[idx];
                        if (gr > 0) {
                            s += in[(gr - 1) * cols + gc];
                        }
                        if (gr + 1 < rows) {
                            s += in[(gr + 1) * cols + gc];
                        }
                        if (gc > 0) {
                            s += in[gr * cols + (gc - 1)];
                        }
                        if (gc + 1 < cols) {
                            s += in[gr * cols + (gc + 1)];
                        }

                        acc += s;
                    }
                }

                ++d;
            }

            out[o++] = acc / (float)(bh * bw);
        }
    }

    return o;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_wavefront_block_features(const float *in, float *out, int rows, int cols, int block_rows, int block_cols)
{
    if (in == 0 || out == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    int o = 0;

    for (int br = 0; br < rows; br += block_rows) {
        int bh = rows - br;
        if (bh > block_rows) {
            bh = block_rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int bw = cols - bc;
            if (bw > block_cols) {
                bw = block_cols;
            }

            float acc = 0.0f;

            int interior_start = bc;
            if (interior_start < 1) {
                interior_start = 1;
            }

            int interior_end = bc + bw;
            if (interior_end > cols - 1) {
                interior_end = cols - 1;
            }

            int interior_len = interior_end - interior_start;
            size_t vl_acc = 0;
            vfloat32m1_t vacc_vec;
            if (interior_len > 0) {
                vl_acc = __riscv_vsetvl_e32m1((size_t)interior_len);
                vacc_vec = __riscv_vfmv_v_f_f32m1(0.0f, vl_acc);
            }

            for (int r = 0; r < bh; ++r) {
                int gr = br + r;
                const float *row_ptr = in + gr * cols + bc;

                for (int gc = bc; gc < interior_start; ++gc) {
                    float s = in[gr * cols + gc];
                    if (gr > 0) {
                        s += in[(gr - 1) * cols + gc];
                    }
                    if (gr + 1 < rows) {
                        s += in[(gr + 1) * cols + gc];
                    }
                    if (gc > 0) {
                        s += in[gr * cols + (gc - 1)];
                    }
                    if (gc + 1 < cols) {
                        s += in[gr * cols + (gc + 1)];
                    }
                    acc += s;
                }

                if (interior_start < interior_end) {
                    int c = interior_start - bc;
                    int remain = interior_len;

                    while (remain > 0) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)remain);
                        const float *p = row_ptr + c;

                        vfloat32m1_t v = __riscv_vle32_v_f32m1(p, vl);

                        if (gr > 0) {
                            vfloat32m1_t up = __riscv_vle32_v_f32m1(p - cols, vl);
                            v = __riscv_vfadd_vv_f32m1(v, up, vl);
                        }
                        if (gr + 1 < rows) {
                            vfloat32m1_t down = __riscv_vle32_v_f32m1(p + cols, vl);
                            v = __riscv_vfadd_vv_f32m1(v, down, vl);
                        }

                        vfloat32m1_t left = __riscv_vle32_v_f32m1(p - 1, vl);
                        vfloat32m1_t right = __riscv_vle32_v_f32m1(p + 1, vl);
                        v = __riscv_vfadd_vv_f32m1(v, left, vl);
                        v = __riscv_vfadd_vv_f32m1(v, right, vl);

                        vacc_vec = __riscv_vfadd_vv_f32m1(vacc_vec, v, vl);

                        c += (int)vl;
                        remain -= (int)vl;
                    }
                }

                for (int gc = interior_end; gc < bc + bw; ++gc) {
                    float s = in[gr * cols + gc];
                    if (gr > 0) {
                        s += in[(gr - 1) * cols + gc];
                    }
                    if (gr + 1 < rows) {
                        s += in[(gr + 1) * cols + gc];
                    }
                    if (gc > 0) {
                        s += in[gr * cols + (gc - 1)];
                    }
                    if (gc + 1 < cols) {
                        s += in[gr * cols + (gc + 1)];
                    }
                    acc += s;
                }
            }

            if (interior_len > 0) {
                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl_acc);
                vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc_vec, vzero, vl_acc);
                acc += __riscv_vfmv_f_s_f32m1_f32(vred);
            }

            out[o++] = acc / (float)(bh * bw);
        }
    }

    return o;
}

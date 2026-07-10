/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5215
 * Dataset record id: teacher::codenet_ce78a22526a8cb09_variant_b::grounded_direct_v1
 * sample_id: codenet_ce78a22526a8cb09_variant_b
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
void reorder_blocks_and_spread(const float *input, float *output, int rows, int cols, int block_h, int block_w) {
    if (!input || !output || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r * cols + c] = input[r * cols + c];
        }
    }

    for (int br = 0; br < rows; br += block_h) {
        int h = block_h;
        if (br + h > rows) {
            h = rows - br;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int w = block_w;
            if (bc + w > cols) {
                w = cols - bc;
            }

            int active = h * w;
            for (int k = active; k > 1; --k) {
                int max_local = 0;
                float max_value = output[br * cols + bc];

                for (int idx = 0; idx < k; ++idx) {
                    int rr = br + idx / w;
                    int cc = bc + idx % w;
                    float v = output[rr * cols + cc];
                    if (v >= max_value) {
                        max_value = v;
                        max_local = idx;
                    }
                }

                int tail_local = k - 1;
                if (max_local != tail_local) {
                    int mr = br + max_local / w;
                    int mc = bc + max_local % w;
                    int tr = br + tail_local / w;
                    int tc = bc + tail_local % w;

                    float tmp = output[mr * cols + mc];
                    output[mr * cols + mc] = output[tr * cols + tc];
                    output[tr * cols + tc] = tmp;
                }

                int tr = br + tail_local / w;
                int tc = bc + tail_local % w;
                float peak = output[tr * cols + tc];

                if (tr > 0) {
                    output[(tr - 1) * cols + tc] += 0.0625f * peak;
                }
                if (tr + 1 < rows) {
                    output[(tr + 1) * cols + tc] += 0.0625f * peak;
                }
                if (tc > 0) {
                    output[tr * cols + (tc - 1)] += 0.0625f * peak;
                }
                if (tc + 1 < cols) {
                    output[tr * cols + (tc + 1)] += 0.0625f * peak;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_blocks_and_spread(const float *input, float *output, int rows, int cols, int block_h, int block_w)
{
    if (!input || !output || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const float *in_row = input + r * cols;
        float *out_row = output + r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(in_row + c, vl);
            __riscv_vse32_v_f32m1(out_row + c, v, vl);
            c += (int)vl;
        }
    }

    for (int br = 0; br < rows; br += block_h) {
        int h = block_h;
        if (br + h > rows) {
            h = rows - br;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int w = block_w;
            if (bc + w > cols) {
                w = cols - bc;
            }

            int active = h * w;
            for (int k = active; k > 1; --k) {
                int max_local = 0;
                float max_value = output[br * cols + bc];

                if (max_value == max_value) {
                    const int full_rows = k / w;
                    const int rem = k - full_rows * w;
                    const int last_row = (rem > 0) ? full_rows : (full_rows - 1);

                    for (int local_row = last_row; local_row >= 0; --local_row) {
                        const int len = (local_row == full_rows) ? rem : w;
                        const float *row_ptr = output + (br + local_row) * cols + bc;
                        int off = len;
                        while (off > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)off);
                            const float *end_ptr = row_ptr + (off - 1);
                            vfloat32m1_t vec =
                                __riscv_vlse32_v_f32m1(end_ptr, -(ptrdiff_t)sizeof(float), vl);

                            vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(max_value, vl);
                            vfloat32m1_t vred = __riscv_vfredmax_vs_f32m1_f32m1(vec, vinit, vl);
                            float new_max = __riscv_vfmv_f_s_f32m1_f32(vred);

                            vbool32_t meq = __riscv_vmfeq_vf_f32m1_b32(vec, new_max, vl);
                            long lane = __riscv_vfirst_m_b32(meq, vl);
                            if (lane >= 0) {
                                int local_col = (off - 1) - (int)lane;
                                int cand_local = local_row * w + local_col;
                                if ((new_max > max_value) || (cand_local > max_local)) {
                                    max_value = new_max;
                                    max_local = cand_local;
                                }
                            }

                            off -= (int)vl;
                        }
                    }
                }

                int tail_local = k - 1;
                if (max_local != tail_local) {
                    int mr = br + max_local / w;
                    int mc = bc + max_local % w;
                    int tr = br + tail_local / w;
                    int tc = bc + tail_local % w;

                    float tmp = output[mr * cols + mc];
                    output[mr * cols + mc] = output[tr * cols + tc];
                    output[tr * cols + tc] = tmp;
                }

                int tr = br + tail_local / w;
                int tc = bc + tail_local % w;
                float peak = output[tr * cols + tc];
                float delta = 0.0625f * peak;

                if (tr > 0) {
                    output[(tr - 1) * cols + tc] += delta;
                }
                if (tr + 1 < rows) {
                    output[(tr + 1) * cols + tc] += delta;
                }
                if (tc > 0) {
                    output[tr * cols + (tc - 1)] += delta;
                }
                if (tc + 1 < cols) {
                    output[tr * cols + (tc + 1)] += delta;
                }
            }
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1311
 * Dataset record id: teacher::codenet_2eb3539b36e8e4be_variant_b::grounded_direct_v1
 * sample_id: codenet_2eb3539b36e8e4be_variant_b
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
void block_neighbor_blend(const float *src, float *dst, int rows, int cols, int block_h, int block_w)
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) {
                r_end = rows;
            }
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int idx = r * cols + c;
                    float sum = src[idx];
                    int count = 1;
                    float max_neighbor = src[idx];

                    if (r > 0) {
                        float v = src[idx - cols];
                        sum += v;
                        count++;
                        if (v > max_neighbor) {
                            max_neighbor = v;
                        }
                    }
                    if (r + 1 < rows) {
                        float v = src[idx + cols];
                        sum += v;
                        count++;
                        if (v > max_neighbor) {
                            max_neighbor = v;
                        }
                    }
                    if (c > 0) {
                        float v = src[idx - 1];
                        sum += v;
                        count++;
                        if (v > max_neighbor) {
                            max_neighbor = v;
                        }
                    }
                    if (c + 1 < cols) {
                        float v = src[idx + 1];
                        sum += v;
                        count++;
                        if (v > max_neighbor) {
                            max_neighbor = v;
                        }
                    }

                    if (max_neighbor > src[idx]) {
                        dst[idx] = (sum + max_neighbor) / (float)(count + 1);
                    } else {
                        dst[idx] = sum / (float)count;
                    }

                    c++;
                }
                r++;
            }

            bc += block_w;
        }
        br += block_h;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighbor_blend(const float *src, float *dst, int rows, int cols, int block_h, int block_w)
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    if (src == dst) {
        int br = 0;
        while (br < rows) {
            int bc = 0;
            while (bc < cols) {
                int r_end = br + block_h;
                int c_end = bc + block_w;
                if (r_end > rows) {
                    r_end = rows;
                }
                if (c_end > cols) {
                    c_end = cols;
                }

                int r = br;
                while (r < r_end) {
                    int c = bc;
                    while (c < c_end) {
                        int idx = r * cols + c;
                        float sum = src[idx];
                        int count = 1;
                        float max_neighbor = src[idx];

                        if (r > 0) {
                            float v = src[idx - cols];
                            sum += v;
                            count++;
                            if (v > max_neighbor) {
                                max_neighbor = v;
                            }
                        }
                        if (r + 1 < rows) {
                            float v = src[idx + cols];
                            sum += v;
                            count++;
                            if (v > max_neighbor) {
                                max_neighbor = v;
                            }
                        }
                        if (c > 0) {
                            float v = src[idx - 1];
                            sum += v;
                            count++;
                            if (v > max_neighbor) {
                                max_neighbor = v;
                            }
                        }
                        if (c + 1 < cols) {
                            float v = src[idx + 1];
                            sum += v;
                            count++;
                            if (v > max_neighbor) {
                                max_neighbor = v;
                            }
                        }

                        if (max_neighbor > src[idx]) {
                            dst[idx] = (sum + max_neighbor) / (float)(count + 1);
                        } else {
                            dst[idx] = sum / (float)count;
                        }

                        c++;
                    }
                    r++;
                }

                bc += block_w;
            }
            br += block_h;
        }
        return;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) {
                r_end = rows;
            }
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int row_base = r * cols;
                int c = bc;

                while (c < c_end && c == 0) {
                    int idx = row_base + c;
                    float sum = src[idx];
                    int count = 1;
                    float max_neighbor = src[idx];

                    if (r > 0) {
                        float v = src[idx - cols];
                        sum += v;
                        count++;
                        if (v > max_neighbor) {
                            max_neighbor = v;
                        }
                    }
                    if (r + 1 < rows) {
                        float v = src[idx + cols];
                        sum += v;
                        count++;
                        if (v > max_neighbor) {
                            max_neighbor = v;
                        }
                    }
                    if (c + 1 < cols) {
                        float v = src[idx + 1];
                        sum += v;
                        count++;
                        if (v > max_neighbor) {
                            max_neighbor = v;
                        }
                    }

                    if (max_neighbor > src[idx]) {
                        dst[idx] = (sum + max_neighbor) / (float)(count + 1);
                    } else {
                        dst[idx] = sum / (float)count;
                    }
                    c++;
                }

                int vec_end = c_end;
                if (vec_end > cols - 1) {
                    vec_end = cols - 1;
                }
                if (c < 1) {
                    c = 1;
                }

                const int has_up = (r > 0);
                const int has_down = (r + 1 < rows);
                const float denom0 = (float)(3 + has_up + has_down);
                const float denom1 = denom0 + 1.0f;

                while (c < vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));
                    const float *center_ptr = src + row_base + c;

                    vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(center_ptr, vl);
                    vfloat32m1_t vsum = vcenter;
                    vfloat32m1_t vmax = vcenter;

                    if (has_up) {
                        vfloat32m1_t vup = __riscv_vle32_v_f32m1(center_ptr - cols, vl);
                        vsum = __riscv_vfadd_vv_f32m1(vsum, vup, vl);
                        vmax = __riscv_vfmax_vv_f32m1(vmax, vup, vl);
                    }
                    if (has_down) {
                        vfloat32m1_t vdown = __riscv_vle32_v_f32m1(center_ptr + cols, vl);
                        vsum = __riscv_vfadd_vv_f32m1(vsum, vdown, vl);
                        vmax = __riscv_vfmax_vv_f32m1(vmax, vdown, vl);
                    }

                    vfloat32m1_t vleft = __riscv_vle32_v_f32m1(center_ptr - 1, vl);
                    vfloat32m1_t vright = __riscv_vle32_v_f32m1(center_ptr + 1, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vleft, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vright, vl);
                    vmax = __riscv_vfmax_vv_f32m1(vmax, vleft, vl);
                    vmax = __riscv_vfmax_vv_f32m1(vmax, vright, vl);

                    vbool32_t m_use_max = __riscv_vmfgt_vv_f32m1_b32(vmax, vcenter, vl);
                    vfloat32m1_t out0 = __riscv_vfdiv_vf_f32m1(vsum, denom0, vl);
                    vfloat32m1_t out1 = __riscv_vfdiv_vf_f32m1(__riscv_vfadd_vv_f32m1(vsum, vmax, vl), denom1, vl);
                    vfloat32m1_t out = __riscv_vmerge_vvm_f32m1(out0, out1, m_use_max, vl);
                    __riscv_vse32_v_f32m1(dst + row_base + c, out, vl);

                    c += (int)vl;
                }

                while (c < c_end) {
                    int idx = row_base + c;
                    float sum = src[idx];
                    int count = 1;
                    float max_neighbor = src[idx];

                    if (r > 0) {
                        float v = src[idx - cols];
                        sum += v;
                        count++;
                        if (v > max_neighbor) {
                            max_neighbor = v;
                        }
                    }
                    if (r + 1 < rows) {
                        float v = src[idx + cols];
                        sum += v;
                        count++;
                        if (v > max_neighbor) {
                            max_neighbor = v;
                        }
                    }
                    if (c > 0) {
                        float v = src[idx - 1];
                        sum += v;
                        count++;
                        if (v > max_neighbor) {
                            max_neighbor = v;
                        }
                    }
                    if (c + 1 < cols) {
                        float v = src[idx + 1];
                        sum += v;
                        count++;
                        if (v > max_neighbor) {
                            max_neighbor = v;
                        }
                    }

                    if (max_neighbor > src[idx]) {
                        dst[idx] = (sum + max_neighbor) / (float)(count + 1);
                    } else {
                        dst[idx] = sum / (float)count;
                    }

                    c++;
                }

                r++;
            }

            bc += block_w;
        }
        br += block_h;
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1899
 * Dataset record id: teacher::codenet_442c3c5bf25aa7ca_variant_b::grounded_direct_v1
 * sample_id: codenet_442c3c5bf25aa7ca_variant_b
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
int tiled_neighbor_accumulate(const float *src, float *dst, int rows, int cols, int stride, int a, int b) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || a <= 0 || b <= 0) {
        return 0;
    }

    int A = a;
    int B = b;
    while (1) {
        if (A > B) {
            B = ((A + b - 1) / b) * b;
        } else {
            A = ((B + a - 1) / a) * a;
        }
        if (A == B) {
            break;
        }
    }

    int block = A;
    int rb = 0;
    while (rb < rows) {
        int r_end = rb + block;
        if (r_end > rows) {
            r_end = rows;
        }

        int cb = 0;
        while (cb < cols) {
            int c_end = cb + block;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = rb;
            while (r < r_end) {
                int c = cb;
                while (c < c_end) {
                    float sum = src[r * stride + c];
                    int cnt = 1;

                    if (r > 0) {
                        sum += src[(r - 1) * stride + c];
                        cnt++;
                    }
                    if (r + 1 < rows) {
                        sum += src[(r + 1) * stride + c];
                        cnt++;
                    }
                    if (c > 0) {
                        sum += src[r * stride + (c - 1)];
                        cnt++;
                    }
                    if (c + 1 < cols) {
                        sum += src[r * stride + (c + 1)];
                        cnt++;
                    }

                    dst[r * stride + c] = sum / (float)cnt;
                    c++;
                }
                r++;
            }

            cb = c_end;
        }

        rb = r_end;
    }

    return block;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tiled_neighbor_accumulate(const float *src, float *dst, int rows, int cols, int stride, int a, int b) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || a <= 0 || b <= 0) {
        return 0;
    }

    int A = a;
    int B = b;
    while (1) {
        if (A > B) {
            B = ((A + b - 1) / b) * b;
        } else {
            A = ((B + a - 1) / a) * a;
        }
        if (A == B) {
            break;
        }
    }

    int block = A;
    int rb = 0;
    while (rb < rows) {
        int r_end = rb + block;
        if (r_end > rows) {
            r_end = rows;
        }

        int cb = 0;
        while (cb < cols) {
            int c_end = cb + block;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = rb;
            while (r < r_end) {
                const float *row_ptr = src + r * stride;
                float *dst_row = dst + r * stride;
                int has_up = (r > 0);
                int has_down = (r + 1 < rows);
                const float *up_row = has_up ? (src + (r - 1) * stride) : (const float *)0;
                const float *down_row = has_down ? (src + (r + 1) * stride) : (const float *)0;

                int c = cb;
                int left_end = c_end;
                if (left_end > 1) {
                    left_end = 1;
                }

                while (c < left_end) {
                    float sum = row_ptr[c];
                    int cnt = 1;

                    if (has_up) {
                        sum += up_row[c];
                        cnt++;
                    }
                    if (has_down) {
                        sum += down_row[c];
                        cnt++;
                    }
                    if (c > 0) {
                        sum += row_ptr[c - 1];
                        cnt++;
                    }
                    if (c + 1 < cols) {
                        sum += row_ptr[c + 1];
                        cnt++;
                    }

                    dst_row[c] = sum / (float)cnt;
                    c++;
                }

                int mid_end = c_end;
                if (mid_end > cols - 1) {
                    mid_end = cols - 1;
                }
                if (mid_end < c) {
                    mid_end = c;
                }

                if (c < mid_end) {
                    int cnt = 3 + has_up + has_down;
                    float inv_cnt = 1.0f / (float)cnt;
                    while (c < mid_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(mid_end - c));

                        vfloat32m1_t v_sum = __riscv_vle32_v_f32m1(row_ptr + c, vl);
                        if (has_up) {
                            vfloat32m1_t v_up = __riscv_vle32_v_f32m1(up_row + c, vl);
                            v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_up, vl);
                        }
                        if (has_down) {
                            vfloat32m1_t v_down = __riscv_vle32_v_f32m1(down_row + c, vl);
                            v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_down, vl);
                        }

                        vfloat32m1_t v_left = __riscv_vle32_v_f32m1(row_ptr + c - 1, vl);
                        vfloat32m1_t v_right = __riscv_vle32_v_f32m1(row_ptr + c + 1, vl);
                        v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_left, vl);
                        v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_right, vl);
                        v_sum = __riscv_vfmul_vf_f32m1(v_sum, inv_cnt, vl);

                        __riscv_vse32_v_f32m1(dst_row + c, v_sum, vl);
                        c += (int)vl;
                    }
                }

                while (c < c_end) {
                    float sum = row_ptr[c];
                    int cnt = 1;

                    if (has_up) {
                        sum += up_row[c];
                        cnt++;
                    }
                    if (has_down) {
                        sum += down_row[c];
                        cnt++;
                    }
                    if (c > 0) {
                        sum += row_ptr[c - 1];
                        cnt++;
                    }
                    if (c + 1 < cols) {
                        sum += row_ptr[c + 1];
                        cnt++;
                    }

                    dst_row[c] = sum / (float)cnt;
                    c++;
                }

                r++;
            }

            cb = c_end;
        }

        rb = r_end;
    }

    return block;
}

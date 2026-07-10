/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0431
 * Dataset record id: teacher::codenet_09e2b8edb890c727_variant_b::grounded_direct_v1
 * sample_id: codenet_09e2b8edb890c727_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
void top3_neighborhood_sum(const int *src, int rows, int cols, int *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int window[9];
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    window[count++] = src[rr * cols + cc];
                }
            }

            int top = count < 3 ? count : 3;
            for (int i = 0; i < top; ++i) {
                int max_idx = i;
                for (int j = i + 1; j < count; ++j) {
                    if (window[j] > window[max_idx]) {
                        max_idx = j;
                    }
                }
                if (max_idx != i) {
                    int tmp = window[i];
                    window[i] = window[max_idx];
                    window[max_idx] = tmp;
                }
            }

            int sum = 0;
            for (int k = 0; k < top; ++k) {
                sum += window[k];
            }
            dst[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void top3_neighborhood_sum(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int best0 = INT32_MIN;
                int best1 = INT32_MIN;
                int best2 = INT32_MIN;
                int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if ((unsigned)rr >= (unsigned)rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if ((unsigned)cc >= (unsigned)cols) {
                            continue;
                        }
                        int v = src[rr * cols + cc];
                        if (v > best0) {
                            best2 = best1;
                            best1 = best0;
                            best0 = v;
                        } else if (v > best1) {
                            best2 = best1;
                            best1 = v;
                        } else if (v > best2) {
                            best2 = v;
                        }
                        ++count;
                    }
                }

                int sum = 0;
                if (count >= 1) sum += best0;
                if (count >= 2) sum += best1;
                if (count >= 3) sum += best2;
                dst[r * cols + c] = sum;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;

        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int best0 = INT32_MIN;
                int best1 = INT32_MIN;
                int best2 = INT32_MIN;
                int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if ((unsigned)rr >= (unsigned)rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if ((unsigned)cc >= (unsigned)cols) {
                            continue;
                        }
                        int v = src[rr * cols + cc];
                        if (v > best0) {
                            best2 = best1;
                            best1 = best0;
                            best0 = v;
                        } else if (v > best1) {
                            best2 = best1;
                            best1 = v;
                        } else if (v > best2) {
                            best2 = v;
                        }
                        ++count;
                    }
                }

                int sum = 0;
                if (count >= 1) sum += best0;
                if (count >= 2) sum += best1;
                if (count >= 3) sum += best2;
                dst[row_off + c] = sum;
            }
            continue;
        }

        {
            int c = 0;
            int best0 = INT32_MIN;
            int best1 = INT32_MIN;
            int best2 = INT32_MIN;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                for (int dc = 0; dc <= 1; ++dc) {
                    int v = src[rr * cols + (c + dc)];
                    if (v > best0) {
                        best2 = best1;
                        best1 = best0;
                        best0 = v;
                    } else if (v > best1) {
                        best2 = best1;
                        best1 = v;
                    } else if (v > best2) {
                        best2 = v;
                    }
                    ++count;
                }
            }
            int sum = best0 + best1 + best2;
            dst[row_off + 0] = sum;
        }

        const int *row0 = src + (r - 1) * cols;
        const int *row1 = src + r * cols;
        const int *row2 = src + (r + 1) * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + (c - 1), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row0 + (c + 1), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + (c - 1), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row1 + (c + 1), vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(row2 + (c - 1), vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row2 + c, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row2 + (c + 1), vl);

            vint32m1_t vmin = __riscv_vmv_v_x_i32m1(INT32_MIN, vl);
            vint32m1_t t0 = vmin;
            vint32m1_t t1 = vmin;
            vint32m1_t t2 = vmin;

#define INSERT_TOP3(val)                                  \
    do {                                                  \
        vint32m1_t m0 = __riscv_vmax_vv_i32m1(t0, (val), vl); \
        vint32m1_t x0 = __riscv_vmin_vv_i32m1(t0, (val), vl); \
        t0 = m0;                                          \
        vint32m1_t m1 = __riscv_vmax_vv_i32m1(t1, x0, vl);    \
        vint32m1_t x1 = __riscv_vmin_vv_i32m1(t1, x0, vl);    \
        t1 = m1;                                          \
        t2 = __riscv_vmax_vv_i32m1(t2, x1, vl);               \
    } while (0)

            INSERT_TOP3(v00);
            INSERT_TOP3(v01);
            INSERT_TOP3(v02);
            INSERT_TOP3(v10);
            INSERT_TOP3(v11);
            INSERT_TOP3(v12);
            INSERT_TOP3(v20);
            INSERT_TOP3(v21);
            INSERT_TOP3(v22);

#undef INSERT_TOP3

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(t0, t1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, t2, vl);
            __riscv_vse32_v_i32m1(dst + row_off + c, vsum, vl);
            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int best0 = INT32_MIN;
            int best1 = INT32_MIN;
            int best2 = INT32_MIN;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                for (int dc = -1; dc <= 0; ++dc) {
                    int v = src[rr * cols + (c_last + dc)];
                    if (v > best0) {
                        best2 = best1;
                        best1 = best0;
                        best0 = v;
                    } else if (v > best1) {
                        best2 = best1;
                        best1 = v;
                    } else if (v > best2) {
                        best2 = v;
                    }
                    ++count;
                }
            }
            int sum = best0 + best1 + best2;
            dst[row_off + c_last] = sum;
        }
    }
}

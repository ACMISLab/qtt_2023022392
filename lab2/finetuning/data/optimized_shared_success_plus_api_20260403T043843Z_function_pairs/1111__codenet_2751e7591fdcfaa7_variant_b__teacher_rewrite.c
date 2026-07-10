/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1111
 * Dataset record id: teacher::codenet_2751e7591fdcfaa7_variant_b::grounded_direct_v1
 * sample_id: codenet_2751e7591fdcfaa7_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void armstrong_neighborhood_accumulate(const int *matrix, int rows, int cols, int stride, int *out, int out_stride)
{
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int total = 0;
            int dr = -1;
            while (dr <= 1) {
                int rr = r + dr;
                if (rr >= 0 && rr < rows) {
                    const int *src_row = matrix + rr * stride;
                    int dc = -1;
                    while (dc <= 1) {
                        int cc = c + dc;
                        if (cc >= 0 && cc < cols) {
                            long long value = *(src_row + cc);
                            if (value < 0) {
                                value = -value;
                            }

                            int digits = 0;
                            long long temp = value;
                            if (temp == 0) {
                                digits = 1;
                            }
                            while (temp > 0) {
                                digits++;
                                temp /= 10;
                            }

                            int armstrong_like = 0;
                            temp = value;
                            while (temp > 0) {
                                int d = (int)(temp % 10);
                                int p = 1;
                                int k = 0;
                                while (k < digits) {
                                    p *= d;
                                    k++;
                                }
                                armstrong_like += p;
                                temp /= 10;
                            }

                            total += armstrong_like;
                        }
                        dc++;
                    }
                }
                dr++;
            }
            out[r * out_stride + c] = total;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void armstrong_neighborhood_accumulate(const int *matrix, int rows, int cols, int stride, int *out, int out_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    void *malloc(size_t);
    void free(void *);

    const size_t ncols = (size_t)cols;
    if (ncols > (SIZE_MAX / (3u * sizeof(int)))) {
        int r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int total = 0;
                int dr = -1;
                while (dr <= 1) {
                    int rr = r + dr;
                    if (rr >= 0 && rr < rows) {
                        const int *src_row = matrix + rr * stride;
                        int dc = -1;
                        while (dc <= 1) {
                            int cc = c + dc;
                            if (cc >= 0 && cc < cols) {
                                long long value = *(src_row + cc);
                                if (value < 0) {
                                    value = -value;
                                }

                                int digits = 0;
                                long long temp = value;
                                if (temp == 0) {
                                    digits = 1;
                                }
                                while (temp > 0) {
                                    digits++;
                                    temp /= 10;
                                }

                                int armstrong_like = 0;
                                temp = value;
                                while (temp > 0) {
                                    int d = (int)(temp % 10);
                                    int p = 1;
                                    int k = 0;
                                    while (k < digits) {
                                        p *= d;
                                        k++;
                                    }
                                    armstrong_like += p;
                                    temp /= 10;
                                }

                                total += armstrong_like;
                            }
                            dc++;
                        }
                    }
                    dr++;
                }
                out[r * out_stride + c] = total;
                c++;
            }
            r++;
        }
        return;
    }

    int *buf = (int *)malloc(ncols * 3u * sizeof(int));
    if (!buf) {
        int r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int total = 0;
                int dr = -1;
                while (dr <= 1) {
                    int rr = r + dr;
                    if (rr >= 0 && rr < rows) {
                        const int *src_row = matrix + rr * stride;
                        int dc = -1;
                        while (dc <= 1) {
                            int cc = c + dc;
                            if (cc >= 0 && cc < cols) {
                                long long value = *(src_row + cc);
                                if (value < 0) {
                                    value = -value;
                                }

                                int digits = 0;
                                long long temp = value;
                                if (temp == 0) {
                                    digits = 1;
                                }
                                while (temp > 0) {
                                    digits++;
                                    temp /= 10;
                                }

                                int armstrong_like = 0;
                                temp = value;
                                while (temp > 0) {
                                    int d = (int)(temp % 10);
                                    int p = 1;
                                    int k = 0;
                                    while (k < digits) {
                                        p *= d;
                                        k++;
                                    }
                                    armstrong_like += p;
                                    temp /= 10;
                                }

                                total += armstrong_like;
                            }
                            dc++;
                        }
                    }
                    dr++;
                }
                out[r * out_stride + c] = total;
                c++;
            }
            r++;
        }
        return;
    }

    int *prev = buf;
    int *curr = buf + cols;
    int *next = buf + 2 * cols;

    for (int c = 0; c < cols; ++c) {
        prev[c] = 0;
    }

    {
        const int *src_row = matrix;
        for (int c = 0; c < cols; ++c) {
            long long value = src_row[c];
            if (value < 0) {
                value = -value;
            }

            int digits = 0;
            long long temp = value;
            if (temp == 0) {
                digits = 1;
            }
            while (temp > 0) {
                digits++;
                temp /= 10;
            }

            int armstrong_like = 0;
            temp = value;
            while (temp > 0) {
                int d = (int)(temp % 10);
                int p = 1;
                for (int k = 0; k < digits; ++k) {
                    p *= d;
                }
                armstrong_like += p;
                temp /= 10;
            }
            curr[c] = armstrong_like;
        }
    }

    if (rows > 1) {
        const int *src_row = matrix + stride;
        for (int c = 0; c < cols; ++c) {
            long long value = src_row[c];
            if (value < 0) {
                value = -value;
            }

            int digits = 0;
            long long temp = value;
            if (temp == 0) {
                digits = 1;
            }
            while (temp > 0) {
                digits++;
                temp /= 10;
            }

            int armstrong_like = 0;
            temp = value;
            while (temp > 0) {
                int d = (int)(temp % 10);
                int p = 1;
                for (int k = 0; k < digits; ++k) {
                    p *= d;
                }
                armstrong_like += p;
                temp /= 10;
            }
            next[c] = armstrong_like;
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            next[c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = out + r * out_stride;

        if (cols == 1) {
            out_row[0] = prev[0] + curr[0] + next[0];
        } else {
            out_row[0] = prev[0] + prev[1] + curr[0] + curr[1] + next[0] + next[1];
            out_row[cols - 1] = prev[cols - 1] + prev[cols - 2] + curr[cols - 1] + curr[cols - 2] +
                               next[cols - 1] + next[cols - 2];

            int c = 1;
            while (c < cols - 1) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vl);

                vint32m1_t va0 = __riscv_vle32_v_i32m1((const int32_t *)(prev + c - 1), vl);
                vint32m1_t va1 = __riscv_vle32_v_i32m1((const int32_t *)(prev + c), vl);
                vint32m1_t va2 = __riscv_vle32_v_i32m1((const int32_t *)(prev + c + 1), vl);
                vint32m1_t vas = __riscv_vadd_vv_i32m1(va0, va1, vl);
                vas = __riscv_vadd_vv_i32m1(vas, va2, vl);
                vtotal = __riscv_vadd_vv_i32m1(vtotal, vas, vl);

                vint32m1_t vb0 = __riscv_vle32_v_i32m1((const int32_t *)(curr + c - 1), vl);
                vint32m1_t vb1 = __riscv_vle32_v_i32m1((const int32_t *)(curr + c), vl);
                vint32m1_t vb2 = __riscv_vle32_v_i32m1((const int32_t *)(curr + c + 1), vl);
                vint32m1_t vbs = __riscv_vadd_vv_i32m1(vb0, vb1, vl);
                vbs = __riscv_vadd_vv_i32m1(vbs, vb2, vl);
                vtotal = __riscv_vadd_vv_i32m1(vtotal, vbs, vl);

                vint32m1_t vc0 = __riscv_vle32_v_i32m1((const int32_t *)(next + c - 1), vl);
                vint32m1_t vc1 = __riscv_vle32_v_i32m1((const int32_t *)(next + c), vl);
                vint32m1_t vc2 = __riscv_vle32_v_i32m1((const int32_t *)(next + c + 1), vl);
                vint32m1_t vcs = __riscv_vadd_vv_i32m1(vc0, vc1, vl);
                vcs = __riscv_vadd_vv_i32m1(vcs, vc2, vl);
                vtotal = __riscv_vadd_vv_i32m1(vtotal, vcs, vl);

                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vtotal, vl);
                c += (int)vl;
            }
        }

        int *tmp = prev;
        prev = curr;
        curr = next;
        next = tmp;

        const int row_to_compute = r + 2;
        if (row_to_compute < rows) {
            const int *src_row = matrix + row_to_compute * stride;
            for (int c = 0; c < cols; ++c) {
                long long value = src_row[c];
                if (value < 0) {
                    value = -value;
                }

                int digits = 0;
                long long temp = value;
                if (temp == 0) {
                    digits = 1;
                }
                while (temp > 0) {
                    digits++;
                    temp /= 10;
                }

                int armstrong_like = 0;
                temp = value;
                while (temp > 0) {
                    int d = (int)(temp % 10);
                    int p = 1;
                    for (int k = 0; k < digits; ++k) {
                        p *= d;
                    }
                    armstrong_like += p;
                    temp /= 10;
                }
                next[c] = armstrong_like;
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                next[c] = 0;
            }
        }
    }

    free(buf);
}

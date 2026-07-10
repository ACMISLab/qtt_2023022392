/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5011
 * Dataset record id: teacher::codenet_c457dac6c2f37de9_variant_b::grounded_direct_v1
 * sample_id: codenet_c457dac6c2f37de9_variant_b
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
void blocked_neighborhood_filter(const int *src, int rows, int cols, int src_stride,
                                 int *dst, int dst_stride, unsigned int num) {
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    int total_bits = 0;
    unsigned int temp = num;
    while (temp != 0U) {
        total_bits++;
        temp >>= 1;
    }
    if (total_bits == 0) {
        total_bits = 1;
    }

    int block_h = (total_bits % 4) + 1;
    int block_w = ((total_bits / 2) % 4) + 1;

    int br = 0;
    while (br < rows) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int sum = 0;
                    int count = 0;

                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    sum += src[rr * src_stride + cc];
                                    count++;
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    int avg = sum / count;
                    int cur = src[r * src_stride + c];
                    if ((total_bits & 1) == 0) {
                        dst[r * dst_stride + c] = avg + (cur - avg) / 2;
                    } else {
                        dst[r * dst_stride + c] = avg;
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
void blocked_neighborhood_filter(const int *src, int rows, int cols, int src_stride, int *dst,
                                 int dst_stride, unsigned int num) {
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    int total_bits = 0;
    unsigned int temp = num;
    while (temp != 0U) {
        total_bits++;
        temp >>= 1;
    }
    if (total_bits == 0) {
        total_bits = 1;
    }

    const int even_blend = ((total_bits & 1) == 0);

    if (src == dst) {
        int block_h = (total_bits % 4) + 1;
        int block_w = ((total_bits / 2) % 4) + 1;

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
                        int sum = 0;
                        int count = 0;

                        for (int rr = r - 1; rr <= r + 1; ++rr) {
                            if ((unsigned)rr < (unsigned)rows) {
                                const int *srow = src + rr * src_stride;
                                for (int cc = c - 1; cc <= c + 1; ++cc) {
                                    if ((unsigned)cc < (unsigned)cols) {
                                        sum += srow[cc];
                                        count++;
                                    }
                                }
                            }
                        }

                        int avg = sum / count;
                        int cur = src[r * src_stride + c];
                        if (even_blend) {
                            dst[r * dst_stride + c] = avg + (cur - avg) / 2;
                        } else {
                            dst[r * dst_stride + c] = avg;
                        }
                    }
                }
            }
        }
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int count = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if ((unsigned)rr < (unsigned)rows) {
                        const int *srow = src + rr * src_stride;
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if ((unsigned)cc < (unsigned)cols) {
                                sum += srow[cc];
                                count++;
                            }
                        }
                    }
                }

                int avg = sum / count;
                int cur = src[r * src_stride + c];
                if (even_blend) {
                    dst[r * dst_stride + c] = avg + (cur - avg) / 2;
                } else {
                    dst[r * dst_stride + c] = avg;
                }
            }
        }
        return;
    }

    {
        int r = 0;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int count = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr < (unsigned)rows) {
                    const int *srow = src + rr * src_stride;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if ((unsigned)cc < (unsigned)cols) {
                            sum += srow[cc];
                            count++;
                        }
                    }
                }
            }

            int avg = sum / count;
            int cur = src[r * src_stride + c];
            if (even_blend) {
                dst[r * dst_stride + c] = avg + (cur - avg) / 2;
            } else {
                dst[r * dst_stride + c] = avg;
            }
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            int sum = 0;
            int count = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr < (unsigned)rows) {
                    const int *srow = src + rr * src_stride;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if ((unsigned)cc < (unsigned)cols) {
                            sum += srow[cc];
                            count++;
                        }
                    }
                }
            }

            int avg = sum / count;
            int cur = src[r * src_stride + c];
            if (even_blend) {
                dst[r * dst_stride + c] = avg + (cur - avg) / 2;
            } else {
                dst[r * dst_stride + c] = avg;
            }
        }

        int c = 1;
        const int interior_end = cols - 1;
        const int top_base = (r - 1) * src_stride;
        const int mid_base = r * src_stride;
        const int bot_base = (r + 1) * src_stride;

        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            const int32_t *top_ptr = (const int32_t *)(src + top_base + c);
            const int32_t *mid_ptr = (const int32_t *)(src + mid_base + c);
            const int32_t *bot_ptr = (const int32_t *)(src + bot_base + c);

            vint32m1_t sum_v = __riscv_vle32_v_i32m1(top_ptr - 1, vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, __riscv_vle32_v_i32m1(top_ptr, vl), vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, __riscv_vle32_v_i32m1(top_ptr + 1, vl), vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, __riscv_vle32_v_i32m1(mid_ptr - 1, vl), vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, __riscv_vle32_v_i32m1(mid_ptr, vl), vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, __riscv_vle32_v_i32m1(mid_ptr + 1, vl), vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, __riscv_vle32_v_i32m1(bot_ptr - 1, vl), vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, __riscv_vle32_v_i32m1(bot_ptr, vl), vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, __riscv_vle32_v_i32m1(bot_ptr + 1, vl), vl);

            vint32m1_t avg_v = __riscv_vdiv_vx_i32m1(sum_v, 9, vl);

            if (even_blend) {
                vint32m1_t cur_v = __riscv_vle32_v_i32m1(mid_ptr, vl);
                vint32m1_t diff_v = __riscv_vsub_vv_i32m1(cur_v, avg_v, vl);
                vint32m1_t half_v = __riscv_vdiv_vx_i32m1(diff_v, 2, vl);
                vint32m1_t out_v = __riscv_vadd_vv_i32m1(avg_v, half_v, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + r * dst_stride + c), out_v, vl);
            } else {
                __riscv_vse32_v_i32m1((int32_t *)(dst + r * dst_stride + c), avg_v, vl);
            }

            c += (int)vl;
        }

        {
            int c_right = cols - 1;
            int sum = 0;
            int count = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr < (unsigned)rows) {
                    const int *srow = src + rr * src_stride;
                    for (int cc = c_right - 1; cc <= c_right + 1; ++cc) {
                        if ((unsigned)cc < (unsigned)cols) {
                            sum += srow[cc];
                            count++;
                        }
                    }
                }
            }

            int avg = sum / count;
            int cur = src[r * src_stride + c_right];
            if (even_blend) {
                dst[r * dst_stride + c_right] = avg + (cur - avg) / 2;
            } else {
                dst[r * dst_stride + c_right] = avg;
            }
        }
    }

    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int count = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr < (unsigned)rows) {
                    const int *srow = src + rr * src_stride;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if ((unsigned)cc < (unsigned)cols) {
                            sum += srow[cc];
                            count++;
                        }
                    }
                }
            }

            int avg = sum / count;
            int cur = src[r * src_stride + c];
            if (even_blend) {
                dst[r * dst_stride + c] = avg + (cur - avg) / 2;
            } else {
                dst[r * dst_stride + c] = avg;
            }
        }
    }
}

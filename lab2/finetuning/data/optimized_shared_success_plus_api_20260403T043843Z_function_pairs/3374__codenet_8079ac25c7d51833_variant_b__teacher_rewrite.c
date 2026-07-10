/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3374
 * Dataset record id: teacher::codenet_8079ac25c7d51833_variant_b::grounded_direct_v1
 * sample_id: codenet_8079ac25c7d51833_variant_b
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
void prime_ring_block_average(const int *src, int *dst, int rows, int cols, int max_stride, int block_size) {
    int prime_flag[1024];

    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (block_size <= 0) {
        block_size = 8;
    }

    int lim = max_stride;
    if (lim > 1023) {
        lim = 1023;
    }

    if (lim < 2) {
        int total = rows * cols;
        for (int i = 0; i < total; ++i) {
            dst[i] = src[i];
        }
        return;
    }

    for (int i = 0; i <= lim; ++i) {
        prime_flag[i] = (i >= 2) ? 1 : 0;
    }

    for (int i = 2; i * i <= lim; ++i) {
        if (prime_flag[i]) {
            for (int j = i * i; j <= lim; j += i) {
                prime_flag[j] = 0;
            }
        }
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    long long sum = src[r * cols + c];
                    int count = 1;

                    for (int d = 2; d <= lim; ++d) {
                        if (!prime_flag[d]) {
                            continue;
                        }

                        int up = r - d;
                        int down = r + d;
                        int left = c - d;
                        int right = c + d;

                        if (up >= 0) {
                            sum += src[up * cols + c];
                            ++count;
                        }
                        if (down < rows) {
                            sum += src[down * cols + c];
                            ++count;
                        }
                        if (left >= 0) {
                            sum += src[r * cols + left];
                            ++count;
                        }
                        if (right < cols) {
                            sum += src[r * cols + right];
                            ++count;
                        }
                    }

                    dst[r * cols + c] = (int)(sum / count);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_ring_block_average(const int *src, int *dst, int rows, int cols, int max_stride, int block_size)
{
    int prime_flag[1024];

    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (block_size <= 0) {
        block_size = 8;
    }

    int lim = max_stride;
    if (lim > 1023) {
        lim = 1023;
    }

    if (lim < 2) {
        int total = rows * cols;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + i, vl);
            __riscv_vse32_v_i32m1(dst + i, v, vl);
            i += (int)vl;
        }
        return;
    }

    for (int i = 0; i <= lim; ++i) {
        prime_flag[i] = (i >= 2) ? 1 : 0;
    }

    for (int i = 2; i * i <= lim; ++i) {
        if (prime_flag[i]) {
            for (int j = i * i; j <= lim; j += i) {
                prime_flag[j] = 0;
            }
        }
    }

    int primes[1024];
    int prime_count = 0;
    for (int d = 2; d <= lim; ++d) {
        if (prime_flag[d]) {
            primes[prime_count++] = d;
        }
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                int max_up = r;
                int max_down = rows - 1 - r;

                int inner_start = bc;
                if (inner_start < lim) {
                    inner_start = lim;
                }
                int inner_end = c_end;
                if (inner_end > cols - lim) {
                    inner_end = cols - lim;
                }
                if (inner_end < inner_start) {
                    inner_end = inner_start;
                }

                for (int c = bc; c < inner_start; ++c) {
                    long long sum = src[row_base + c];
                    int count = 1;

                    for (int pi = 0; pi < prime_count; ++pi) {
                        int d = primes[pi];

                        int up = r - d;
                        int down = r + d;
                        int left = c - d;
                        int right = c + d;

                        if (up >= 0) {
                            sum += src[up * cols + c];
                            ++count;
                        }
                        if (down < rows) {
                            sum += src[down * cols + c];
                            ++count;
                        }
                        if (left >= 0) {
                            sum += src[row_base + left];
                            ++count;
                        }
                        if (right < cols) {
                            sum += src[row_base + right];
                            ++count;
                        }
                    }

                    dst[row_base + c] = (int)(sum / count);
                }

                int c = inner_start;
                while (c < inner_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_end - c));
                    vint32m1_t vbase32 = __riscv_vle32_v_i32m1(src + row_base + c, vl);
                    vint64m2_t sumv = __riscv_vsext_vf2_i64m2(vbase32, vl);

                    int count = 1 + 2 * prime_count;
                    for (int pi = 0; pi < prime_count; ++pi) {
                        int d = primes[pi];
                        if (d <= max_up) {
                            ++count;
                        }
                        if (d <= max_down) {
                            ++count;
                        }

                        vint32m1_t vleft32 = __riscv_vle32_v_i32m1(src + row_base + (c - d), vl);
                        vint32m1_t vright32 = __riscv_vle32_v_i32m1(src + row_base + (c + d), vl);
                        sumv = __riscv_vadd_vv_i64m2(sumv, __riscv_vsext_vf2_i64m2(vleft32, vl), vl);
                        sumv = __riscv_vadd_vv_i64m2(sumv, __riscv_vsext_vf2_i64m2(vright32, vl), vl);

                        if (d <= max_up) {
                            vint32m1_t vup32 = __riscv_vle32_v_i32m1(src + (r - d) * cols + c, vl);
                            sumv = __riscv_vadd_vv_i64m2(sumv, __riscv_vsext_vf2_i64m2(vup32, vl), vl);
                        }
                        if (d <= max_down) {
                            vint32m1_t vdown32 = __riscv_vle32_v_i32m1(src + (r + d) * cols + c, vl);
                            sumv = __riscv_vadd_vv_i64m2(sumv, __riscv_vsext_vf2_i64m2(vdown32, vl), vl);
                        }
                    }

                    vint64m2_t qv = __riscv_vdiv_vx_i64m2(sumv, (long long)count, vl);
                    vint32m1_t out = __riscv_vnsra_wx_i32m1(qv, 0, vl);
                    __riscv_vse32_v_i32m1(dst + row_base + c, out, vl);

                    c += (int)vl;
                }

                for (int c2 = inner_end; c2 < c_end; ++c2) {
                    long long sum = src[row_base + c2];
                    int count = 1;

                    for (int pi = 0; pi < prime_count; ++pi) {
                        int d = primes[pi];

                        int up = r - d;
                        int down = r + d;
                        int left = c2 - d;
                        int right = c2 + d;

                        if (up >= 0) {
                            sum += src[up * cols + c2];
                            ++count;
                        }
                        if (down < rows) {
                            sum += src[down * cols + c2];
                            ++count;
                        }
                        if (left >= 0) {
                            sum += src[row_base + left];
                            ++count;
                        }
                        if (right < cols) {
                            sum += src[row_base + right];
                            ++count;
                        }
                    }

                    dst[row_base + c2] = (int)(sum / count);
                }
            }
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5323
 * Dataset record id: teacher::codenet_d3869f4adb849b07_variant_b::grounded_direct_v1
 * sample_id: codenet_d3869f4adb849b07_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void matrix_neighborhood_totient_average(const unsigned int *src, int rows, int cols, unsigned int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            unsigned long long sum = 0;
            unsigned int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const unsigned int *row_ptr = src + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    unsigned int n = row_ptr[cc];
                    unsigned int phi = n;

                    for (unsigned int f = 2; f <= n / f; ++f) {
                        if (n % f != 0) {
                            continue;
                        }
                        while (n % f == 0) {
                            n /= f;
                        }
                        phi -= phi / f;
                    }
                    if (n > 1) {
                        phi -= phi / n;
                    }

                    sum += phi;
                    ++count;
                }
            }

            dst[r * cols + c] = count ? (unsigned int)(sum / count) : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_neighborhood_totient_average(const unsigned int *src, int rows, int cols, unsigned int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    size_t total = (size_t)rows * (size_t)cols;
    unsigned int *phi_buf = (unsigned int *)__builtin_malloc(total * sizeof(unsigned int));
    if (!phi_buf) {
        return;
    }

    unsigned int max_phi = 0;
    for (size_t i = 0; i < total; ++i) {
        unsigned int n = src[i];
        unsigned int phi = n;

        for (unsigned int f = 2; f <= n / f; ++f) {
            if (n % f != 0) {
                continue;
            }
            do {
                n /= f;
            } while (n % f == 0);
            phi -= phi / f;
        }
        if (n > 1) {
            phi -= phi / n;
        }

        phi_buf[i] = phi;
        if (phi > max_phi) {
            max_phi = phi;
        }
    }

    int can_vectorize = (rows > 2 && cols > 2 && max_phi <= 477218588u);
    if (!can_vectorize) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                unsigned long long sum = 0;
                unsigned int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const unsigned int *row_ptr = phi_buf + (size_t)rr * (size_t)cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += row_ptr[cc];
                        ++count;
                    }
                }

                dst[(size_t)r * (size_t)cols + (size_t)c] = count ? (unsigned int)(sum / count) : 0;
            }
        }
        __builtin_free(phi_buf);
        return;
    }

    for (int c = 0; c < cols; ++c) {
        unsigned long long sum = 0;
        unsigned int count = 0;
        int r = 0;

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            const unsigned int *row_ptr = phi_buf + (size_t)rr * (size_t)cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sum += row_ptr[cc];
                ++count;
            }
        }

        dst[(size_t)c] = count ? (unsigned int)(sum / count) : 0;
    }

    for (int c = 0; c < cols; ++c) {
        unsigned long long sum = 0;
        unsigned int count = 0;
        int r = rows - 1;

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            const unsigned int *row_ptr = phi_buf + (size_t)rr * (size_t)cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sum += row_ptr[cc];
                ++count;
            }
        }

        dst[(size_t)(rows - 1) * (size_t)cols + (size_t)c] = count ? (unsigned int)(sum / count) : 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            unsigned long long sum = 0;
            unsigned int count = 0;
            int c = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const unsigned int *row_ptr = phi_buf + (size_t)rr * (size_t)cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                    ++count;
                }
            }

            dst[(size_t)r * (size_t)cols] = count ? (unsigned int)(sum / count) : 0;
        }

        {
            unsigned long long sum = 0;
            unsigned int count = 0;
            int c = cols - 1;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const unsigned int *row_ptr = phi_buf + (size_t)rr * (size_t)cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                    ++count;
                }
            }

            dst[(size_t)r * (size_t)cols + (size_t)(cols - 1)] = count ? (unsigned int)(sum / count) : 0;
        }

        const uint32_t *row0 = (const uint32_t *)(phi_buf + (size_t)(r - 1) * (size_t)cols);
        const uint32_t *row1 = (const uint32_t *)(phi_buf + (size_t)r * (size_t)cols);
        const uint32_t *row2 = (const uint32_t *)(phi_buf + (size_t)(r + 1) * (size_t)cols);

        size_t c = 1;
        size_t c_end = (size_t)cols - 1;
        size_t out_base = (size_t)r * (size_t)cols;

        while (c < c_end) {
            size_t vl = __riscv_vsetvl_e32m1(c_end - c);

            vuint32m1_t s = __riscv_vmv_v_x_u32m1(0, vl);

            vuint32m1_t v00 = __riscv_vle32_v_u32m1(row0 + c - 1, vl);
            vuint32m1_t v01 = __riscv_vle32_v_u32m1(row0 + c, vl);
            vuint32m1_t v02 = __riscv_vle32_v_u32m1(row0 + c + 1, vl);
            vuint32m1_t v10 = __riscv_vle32_v_u32m1(row1 + c - 1, vl);
            vuint32m1_t v11 = __riscv_vle32_v_u32m1(row1 + c, vl);
            vuint32m1_t v12 = __riscv_vle32_v_u32m1(row1 + c + 1, vl);
            vuint32m1_t v20 = __riscv_vle32_v_u32m1(row2 + c - 1, vl);
            vuint32m1_t v21 = __riscv_vle32_v_u32m1(row2 + c, vl);
            vuint32m1_t v22 = __riscv_vle32_v_u32m1(row2 + c + 1, vl);

            s = __riscv_vadd_vv_u32m1(s, v00, vl);
            s = __riscv_vadd_vv_u32m1(s, v01, vl);
            s = __riscv_vadd_vv_u32m1(s, v02, vl);
            s = __riscv_vadd_vv_u32m1(s, v10, vl);
            s = __riscv_vadd_vv_u32m1(s, v11, vl);
            s = __riscv_vadd_vv_u32m1(s, v12, vl);
            s = __riscv_vadd_vv_u32m1(s, v20, vl);
            s = __riscv_vadd_vv_u32m1(s, v21, vl);
            s = __riscv_vadd_vv_u32m1(s, v22, vl);

            vuint32m1_t avg = __riscv_vdivu_vx_u32m1(s, 9u, vl);
            __riscv_vse32_v_u32m1((uint32_t *)dst + out_base + c, avg, vl);

            c += vl;
        }
    }

    __builtin_free(phi_buf);
}

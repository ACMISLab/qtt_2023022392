/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1368
 * Dataset record id: teacher::codenet_31120037400f90b0_variant_b::grounded_direct_v1
 * sample_id: codenet_31120037400f90b0_variant_b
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
void accumulate_popcount_neighborhood(const unsigned int *matrix, int rows, int cols, int in_stride, int *out, int out_stride)
{
    const int total_bits = (int)(sizeof(unsigned int) * 8);
    const int block = 8;

    if (!matrix || !out || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return;
    }

    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }

                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }

                            unsigned int v = matrix[nr * in_stride + nc];
                            int weight = 0;

                            for (int bit = 0; bit < total_bits; ++bit) {
                                if (v & (1u << bit)) {
                                    weight += 1;
                                }
                            }

                            sum += weight;
                        }
                    }

                    out[r * out_stride + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_popcount_neighborhood(const unsigned int *matrix, int rows, int cols, int in_stride, int *out, int out_stride)
{
    if (!matrix || !out || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return;
    }

    int32_t *w_prev = (int32_t *)__builtin_alloca((size_t)cols * sizeof(int32_t));
    int32_t *w_cur  = (int32_t *)__builtin_alloca((size_t)cols * sizeof(int32_t));
    int32_t *w_next = (int32_t *)__builtin_alloca((size_t)cols * sizeof(int32_t));

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(w_prev + c, v0, vl);
        c += (int)vl;
    }

    {
        const uint32_t *row0 = (const uint32_t *)(const void *)matrix;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vuint32m1_t v = __riscv_vle32_v_u32m1(row0 + c, vl);

            vuint32m1_t t = __riscv_vsrl_vx_u32m1(v, 1, vl);
            t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
            v = __riscv_vsub_vv_u32m1(v, t, vl);

            t = __riscv_vand_vx_u32m1(v, 0x33333333u, vl);
            vuint32m1_t t2 = __riscv_vsrl_vx_u32m1(v, 2, vl);
            t2 = __riscv_vand_vx_u32m1(t2, 0x33333333u, vl);
            v = __riscv_vadd_vv_u32m1(t, t2, vl);

            t = __riscv_vsrl_vx_u32m1(v, 4, vl);
            v = __riscv_vadd_vv_u32m1(v, t, vl);
            v = __riscv_vand_vx_u32m1(v, 0x0f0f0f0fu, vl);

            t = __riscv_vsrl_vx_u32m1(v, 8, vl);
            v = __riscv_vadd_vv_u32m1(v, t, vl);

            t = __riscv_vsrl_vx_u32m1(v, 16, vl);
            v = __riscv_vadd_vv_u32m1(v, t, vl);

            v = __riscv_vand_vx_u32m1(v, 0x3fu, vl);
            __riscv_vse32_v_i32m1(w_cur + c, __riscv_vreinterpret_v_u32m1_i32m1(v), vl);
            c += (int)vl;
        }
    }

    if (rows > 1) {
        const uint32_t *row1 = (const uint32_t *)(const void *)(matrix + (size_t)in_stride);
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vuint32m1_t v = __riscv_vle32_v_u32m1(row1 + c, vl);

            vuint32m1_t t = __riscv_vsrl_vx_u32m1(v, 1, vl);
            t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
            v = __riscv_vsub_vv_u32m1(v, t, vl);

            t = __riscv_vand_vx_u32m1(v, 0x33333333u, vl);
            vuint32m1_t t2 = __riscv_vsrl_vx_u32m1(v, 2, vl);
            t2 = __riscv_vand_vx_u32m1(t2, 0x33333333u, vl);
            v = __riscv_vadd_vv_u32m1(t, t2, vl);

            t = __riscv_vsrl_vx_u32m1(v, 4, vl);
            v = __riscv_vadd_vv_u32m1(v, t, vl);
            v = __riscv_vand_vx_u32m1(v, 0x0f0f0f0fu, vl);

            t = __riscv_vsrl_vx_u32m1(v, 8, vl);
            v = __riscv_vadd_vv_u32m1(v, t, vl);

            t = __riscv_vsrl_vx_u32m1(v, 16, vl);
            v = __riscv_vadd_vv_u32m1(v, t, vl);

            v = __riscv_vand_vx_u32m1(v, 0x3fu, vl);
            __riscv_vse32_v_i32m1(w_next + c, __riscv_vreinterpret_v_u32m1_i32m1(v), vl);
            c += (int)vl;
        }
    } else {
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(w_next + c, v0, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int32_t *out_row = (int32_t *)(out + (size_t)r * (size_t)out_stride);

        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const int32_t *wrow = (dr < 0) ? w_prev : (dr == 0 ? w_cur : w_next);

                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += (int)wrow[cc];
                    }
                }

                out_row[c] = (int32_t)sum;
            }
        } else {
            {
                int c = 0;
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    const int32_t *wrow = (dr < 0) ? w_prev : (dr == 0 ? w_cur : w_next);
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += (int)wrow[cc];
                    }
                }
                out_row[c] = (int32_t)sum;
            }

            int c = 1;
            const int limit = cols - 1;
            while (c < limit) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - c));

                vint32m1_t sumv = __riscv_vle32_v_i32m1(w_prev + c - 1, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(w_prev + c, vl), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(w_prev + c + 1, vl), vl);

                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(w_cur + c - 1, vl), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(w_cur + c, vl), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(w_cur + c + 1, vl), vl);

                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(w_next + c - 1, vl), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(w_next + c, vl), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(w_next + c + 1, vl), vl);

                __riscv_vse32_v_i32m1(out_row + c, sumv, vl);
                c += (int)vl;
            }

            {
                int c_last = cols - 1;
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    const int32_t *wrow = (dr < 0) ? w_prev : (dr == 0 ? w_cur : w_next);
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c_last + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += (int)wrow[cc];
                    }
                }
                out_row[c_last] = (int32_t)sum;
            }
        }

        {
            int32_t *tmp = w_prev;
            w_prev = w_cur;
            w_cur = w_next;
            w_next = tmp;

            int rr_fill = r + 2;
            if (rr_fill < rows) {
                const uint32_t *rowp = (const uint32_t *)(const void *)(matrix + (size_t)rr_fill * (size_t)in_stride);
                for (int c = 0; c < cols; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vuint32m1_t v = __riscv_vle32_v_u32m1(rowp + c, vl);

                    vuint32m1_t t = __riscv_vsrl_vx_u32m1(v, 1, vl);
                    t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
                    v = __riscv_vsub_vv_u32m1(v, t, vl);

                    t = __riscv_vand_vx_u32m1(v, 0x33333333u, vl);
                    vuint32m1_t t2 = __riscv_vsrl_vx_u32m1(v, 2, vl);
                    t2 = __riscv_vand_vx_u32m1(t2, 0x33333333u, vl);
                    v = __riscv_vadd_vv_u32m1(t, t2, vl);

                    t = __riscv_vsrl_vx_u32m1(v, 4, vl);
                    v = __riscv_vadd_vv_u32m1(v, t, vl);
                    v = __riscv_vand_vx_u32m1(v, 0x0f0f0f0fu, vl);

                    t = __riscv_vsrl_vx_u32m1(v, 8, vl);
                    v = __riscv_vadd_vv_u32m1(v, t, vl);

                    t = __riscv_vsrl_vx_u32m1(v, 16, vl);
                    v = __riscv_vadd_vv_u32m1(v, t, vl);

                    v = __riscv_vand_vx_u32m1(v, 0x3fu, vl);
                    __riscv_vse32_v_i32m1(w_next + c, __riscv_vreinterpret_v_u32m1_i32m1(v), vl);
                    c += (int)vl;
                }
            } else {
                for (int c = 0; c < cols; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1(w_next + c, v0, vl);
                    c += (int)vl;
                }
            }
        }
    }
}

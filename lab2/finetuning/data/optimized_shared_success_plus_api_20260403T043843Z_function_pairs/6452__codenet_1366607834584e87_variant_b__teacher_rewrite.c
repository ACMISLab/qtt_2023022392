/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6452
 * Dataset record id: teacher::codenet_1366607834584e87_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1366607834584e87_variant_b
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
void prime_stride_neighborhood_filter(int rows, int cols, const int input[rows][cols], int output[rows][cols], int max_radius) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int bound = rows > cols ? rows : cols;
    int limit = max_radius;
    if (limit > bound - 1) {
        limit = bound - 1;
    }

    if (limit < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                output[r][c] = input[r][c];
            }
        }
        return;
    }

    unsigned char prime[limit + 1];
    for (int i = 0; i <= limit; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    prime[1] = 0;

    for (int i = 4; i <= limit; i += 2) {
        prime[i] = 0;
    }

    for (int i = 3; i <= limit; i += 2) {
        if (prime[i]) {
            long long start = (long long)i * (long long)i;
            if (start <= limit) {
                for (int j = (int)start; j <= limit; j += i) {
                    prime[j] = 0;
                }
            }
        }
    }

    const int tile_r = 8;
    const int tile_c = 8;

    for (int br = 0; br < rows; br += tile_r) {
        int r_end = br + tile_r;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile_c) {
            int c_end = bc + tile_c;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    long long sum = input[r][c];
                    int count = 1;

                    for (int d = 3; d <= limit; d += 2) {
                        if (!prime[d]) {
                            continue;
                        }

                        int up = r - d;
                        int down = r + d;
                        int left = c - d;
                        int right = c + d;

                        if (up >= 0) {
                            sum += input[up][c];
                            ++count;
                        }
                        if (down < rows) {
                            sum += input[down][c];
                            ++count;
                        }
                        if (left >= 0) {
                            sum += input[r][left];
                            ++count;
                        }
                        if (right < cols) {
                            sum += input[r][right];
                            ++count;
                        }
                        if (up >= 0 && left >= 0) {
                            sum += input[up][left];
                            ++count;
                        }
                        if (up >= 0 && right < cols) {
                            sum += input[up][right];
                            ++count;
                        }
                        if (down < rows && left >= 0) {
                            sum += input[down][left];
                            ++count;
                        }
                        if (down < rows && right < cols) {
                            sum += input[down][right];
                            ++count;
                        }
                    }

                    output[r][c] = (int)(sum / count);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_stride_neighborhood_filter(int rows, int cols, const int input[rows][cols], int output[rows][cols], int max_radius)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int bound = rows > cols ? rows : cols;
    int limit = max_radius;
    if (limit > bound - 1) {
        limit = bound - 1;
    }

    if (limit < 3) {
        for (int r = 0; r < rows; ++r) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)&input[r][c], vl);
                __riscv_vse32_v_i32m1((int32_t *)&output[r][c], vin, vl);
                c += (int)vl;
            }
        }
        return;
    }

    unsigned char prime[limit + 1];
    for (int i = 0; i <= limit; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    prime[1] = 0;

    for (int i = 4; i <= limit; i += 2) {
        prime[i] = 0;
    }

    for (int i = 3; i <= limit; i += 2) {
        if (prime[i]) {
            long long start = (long long)i * (long long)i;
            if (start <= limit) {
                for (int j = (int)start; j <= limit; j += i) {
                    prime[j] = 0;
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        const int32_t *row_center = (const int32_t *)&input[r][0];
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vint32m1_t vcenter32 = __riscv_vle32_v_i32m1(row_center + c, vl);
            vint64m2_t vsum = __riscv_vwadd_vx_i64m2(vcenter32, 0, vl);
            vint32m1_t vcount32 = __riscv_vmv_v_x_i32m1(1, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);

            for (int d = 3; d <= limit; d += 2) {
                if (!prime[d]) {
                    continue;
                }

                const int up = r - d;
                if (up >= 0) {
                    const int32_t *row_up = (const int32_t *)&input[up][0];
                    vint32m1_t vup32 = __riscv_vle32_v_i32m1(row_up + c, vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vup32, 0, vl), vl);
                    vcount32 = __riscv_vadd_vx_i32m1(vcount32, 1, vl);
                }

                const int down = r + d;
                if (down < rows) {
                    const int32_t *row_down = (const int32_t *)&input[down][0];
                    vint32m1_t vdown32 = __riscv_vle32_v_i32m1(row_down + c, vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vdown32, 0, vl), vl);
                    vcount32 = __riscv_vadd_vx_i32m1(vcount32, 1, vl);
                }

                vbool32_t m_left = __riscv_vmsgeu_vx_u32m1_b32(vcol, (uint32_t)d, vl);
                vbool32_t m_right;
                const int right_bound = cols - d;
                if (right_bound > 0) {
                    m_right = __riscv_vmsltu_vx_u32m1_b32(vcol, (uint32_t)right_bound, vl);
                } else {
                    m_right = __riscv_vmsltu_vx_u32m1_b32(vcol, 0, vl);
                }

                {
                    vuint32m1_t c_left = __riscv_vsub_vx_u32m1(vcol, (uint32_t)d, vl);
                    vuint32m1_t off_left = __riscv_vsll_vx_u32m1(c_left, 2, vl);
                    vint32m1_t vleft32 = __riscv_vluxei32_v_i32m1_m(m_left, row_center, off_left, vl);
                    vint64m2_t vleft64 = __riscv_vwadd_vx_i64m2(vleft32, 0, vl);
                    vsum = __riscv_vadd_vv_i64m2_m(m_left, vsum, vleft64, vl);
                    vcount32 = __riscv_vadd_vx_i32m1_m(m_left, vcount32, 1, vl);
                }

                {
                    vuint32m1_t c_right = __riscv_vadd_vx_u32m1(vcol, (uint32_t)d, vl);
                    vuint32m1_t off_right = __riscv_vsll_vx_u32m1(c_right, 2, vl);
                    vint32m1_t vright32 = __riscv_vluxei32_v_i32m1_m(m_right, row_center, off_right, vl);
                    vint64m2_t vright64 = __riscv_vwadd_vx_i64m2(vright32, 0, vl);
                    vsum = __riscv_vadd_vv_i64m2_m(m_right, vsum, vright64, vl);
                    vcount32 = __riscv_vadd_vx_i32m1_m(m_right, vcount32, 1, vl);
                }

                if (up >= 0) {
                    const int32_t *row_up = (const int32_t *)&input[up][0];
                    {
                        vuint32m1_t c_left = __riscv_vsub_vx_u32m1(vcol, (uint32_t)d, vl);
                        vuint32m1_t off_left = __riscv_vsll_vx_u32m1(c_left, 2, vl);
                        vint32m1_t vul32 = __riscv_vluxei32_v_i32m1_m(m_left, row_up, off_left, vl);
                        vint64m2_t vul64 = __riscv_vwadd_vx_i64m2(vul32, 0, vl);
                        vsum = __riscv_vadd_vv_i64m2_m(m_left, vsum, vul64, vl);
                        vcount32 = __riscv_vadd_vx_i32m1_m(m_left, vcount32, 1, vl);
                    }
                    {
                        vuint32m1_t c_right = __riscv_vadd_vx_u32m1(vcol, (uint32_t)d, vl);
                        vuint32m1_t off_right = __riscv_vsll_vx_u32m1(c_right, 2, vl);
                        vint32m1_t vur32 = __riscv_vluxei32_v_i32m1_m(m_right, row_up, off_right, vl);
                        vint64m2_t vur64 = __riscv_vwadd_vx_i64m2(vur32, 0, vl);
                        vsum = __riscv_vadd_vv_i64m2_m(m_right, vsum, vur64, vl);
                        vcount32 = __riscv_vadd_vx_i32m1_m(m_right, vcount32, 1, vl);
                    }
                }

                if (down < rows) {
                    const int32_t *row_down = (const int32_t *)&input[down][0];
                    {
                        vuint32m1_t c_left = __riscv_vsub_vx_u32m1(vcol, (uint32_t)d, vl);
                        vuint32m1_t off_left = __riscv_vsll_vx_u32m1(c_left, 2, vl);
                        vint32m1_t vdl32 = __riscv_vluxei32_v_i32m1_m(m_left, row_down, off_left, vl);
                        vint64m2_t vdl64 = __riscv_vwadd_vx_i64m2(vdl32, 0, vl);
                        vsum = __riscv_vadd_vv_i64m2_m(m_left, vsum, vdl64, vl);
                        vcount32 = __riscv_vadd_vx_i32m1_m(m_left, vcount32, 1, vl);
                    }
                    {
                        vuint32m1_t c_right = __riscv_vadd_vx_u32m1(vcol, (uint32_t)d, vl);
                        vuint32m1_t off_right = __riscv_vsll_vx_u32m1(c_right, 2, vl);
                        vint32m1_t vdr32 = __riscv_vluxei32_v_i32m1_m(m_right, row_down, off_right, vl);
                        vint64m2_t vdr64 = __riscv_vwadd_vx_i64m2(vdr32, 0, vl);
                        vsum = __riscv_vadd_vv_i64m2_m(m_right, vsum, vdr64, vl);
                        vcount32 = __riscv_vadd_vx_i32m1_m(m_right, vcount32, 1, vl);
                    }
                }
            }

            vint64m2_t vcount64 = __riscv_vwadd_vx_i64m2(vcount32, 0, vl);
            vint64m2_t vq64 = __riscv_vdiv_vv_i64m2(vsum, vcount64, vl);
            vint32m1_t vout32 = __riscv_vnsra_wx_i32m1(vq64, 0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&output[r][c], vout32, vl);

            c += (int)vl;
        }
    }
}

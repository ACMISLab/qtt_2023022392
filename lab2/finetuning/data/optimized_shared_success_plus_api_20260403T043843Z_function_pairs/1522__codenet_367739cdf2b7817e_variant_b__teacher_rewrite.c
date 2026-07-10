/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1522
 * Dataset record id: teacher::codenet_367739cdf2b7817e_variant_b::grounded_direct_v1
 * sample_id: codenet_367739cdf2b7817e_variant_b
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
void neighborhood_block_mirror_average(const int *src, int *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0)
    {
        return;
    }

    for (int br = 0; br < rows; br += block_h)
    {
        int cur_h = rows - br;
        if (cur_h > block_h)
        {
            cur_h = block_h;
        }

        for (int bc = 0; bc < cols; bc += block_w)
        {
            int cur_w = cols - bc;
            if (cur_w > block_w)
            {
                cur_w = block_w;
            }

            for (int r = 0; r < cur_h; ++r)
            {
                for (int c = 0; c < cur_w; ++c)
                {
                    int sr = br + r;
                    int sc = bc + c;
                    long sum = 0;
                    int count = 0;

                    for (int dr = -1; dr <= 1; ++dr)
                    {
                        int nr = sr + dr;
                        if (nr < 0 || nr >= rows)
                        {
                            continue;
                        }

                        for (int dc = -1; dc <= 1; ++dc)
                        {
                            int nc = sc + dc;
                            if (nc < 0 || nc >= cols)
                            {
                                continue;
                            }

                            sum += src[nr * cols + nc];
                            ++count;
                        }
                    }

                    int mirrored_c = bc + (cur_w - 1 - c);
                    dst[sr * cols + mirrored_c] = (int)(sum / count);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_block_mirror_average(const int *src, int *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0)
    {
        return;
    }

    if (rows < 3 || cols < 3)
    {
        for (int br = 0; br < rows; br += block_h)
        {
            int cur_h = rows - br;
            if (cur_h > block_h)
            {
                cur_h = block_h;
            }

            for (int bc = 0; bc < cols; bc += block_w)
            {
                int cur_w = cols - bc;
                if (cur_w > block_w)
                {
                    cur_w = block_w;
                }

                for (int r = 0; r < cur_h; ++r)
                {
                    for (int c = 0; c < cur_w; ++c)
                    {
                        int sr = br + r;
                        int sc = bc + c;
                        long sum = 0;
                        int count = 0;

                        for (int dr = -1; dr <= 1; ++dr)
                        {
                            int nr = sr + dr;
                            if (nr < 0 || nr >= rows)
                            {
                                continue;
                            }

                            for (int dc = -1; dc <= 1; ++dc)
                            {
                                int nc = sc + dc;
                                if (nc < 0 || nc >= cols)
                                {
                                    continue;
                                }

                                sum += src[nr * cols + nc];
                                ++count;
                            }
                        }

                        int mirrored_c = bc + (cur_w - 1 - c);
                        dst[sr * cols + mirrored_c] = (int)(sum / count);
                    }
                }
            }
        }
        return;
    }

    const int32_t *src32 = (const int32_t *)src;
    int32_t *dst32 = (int32_t *)dst;

    for (int br = 0; br < rows; br += block_h)
    {
        int cur_h = rows - br;
        if (cur_h > block_h)
        {
            cur_h = block_h;
        }

        for (int bc = 0; bc < cols; bc += block_w)
        {
            int cur_w = cols - bc;
            if (cur_w > block_w)
            {
                cur_w = block_w;
            }

            for (int r = 0; r < cur_h; ++r)
            {
                int sr = br + r;
                int row_base_dst = sr * cols;

                int c_vec_start = 0;
                if (bc + c_vec_start < 1)
                {
                    c_vec_start = 1 - bc;
                }
                int c_vec_end = cur_w - 1;
                int max_end = (cols - 2) - bc;
                if (c_vec_end > max_end)
                {
                    c_vec_end = max_end;
                }

                if (c_vec_start <= c_vec_end)
                {
                    for (int c = 0; c < c_vec_start; ++c)
                    {
                        int sc = bc + c;
                        long sum = 0;
                        int count = 0;

                        for (int dr = -1; dr <= 1; ++dr)
                        {
                            int nr = sr + dr;
                            if (nr < 0 || nr >= rows)
                            {
                                continue;
                            }

                            for (int dc = -1; dc <= 1; ++dc)
                            {
                                int nc = sc + dc;
                                if (nc < 0 || nc >= cols)
                                {
                                    continue;
                                }

                                sum += src[nr * cols + nc];
                                ++count;
                            }
                        }

                        int mirrored_c = bc + (cur_w - 1 - c);
                        dst32[row_base_dst + mirrored_c] = (int32_t)(sum / count);
                    }

                    int count_rows = 1 + (sr > 0) + (sr + 1 < rows);
                    int count = count_rows * 3;

                    int c = c_vec_start;

                    while (c <= c_vec_end)
                    {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(c_vec_end - c + 1));

                        int sc = bc + c;

                        vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);

                        if (sr > 0)
                        {
                            const int32_t *p = src32 + (sr - 1) * cols + sc - 1;
                            vint32m1_t v0 = __riscv_vle32_v_i32m1(p, vl);
                            vint32m1_t v1 = __riscv_vle32_v_i32m1(p + 1, vl);
                            vint32m1_t v2 = __riscv_vle32_v_i32m1(p + 2, vl);
                            sumv = __riscv_vadd_vv_i32m1(sumv, v0, vl);
                            sumv = __riscv_vadd_vv_i32m1(sumv, v1, vl);
                            sumv = __riscv_vadd_vv_i32m1(sumv, v2, vl);
                        }

                        {
                            const int32_t *p = src32 + sr * cols + sc - 1;
                            vint32m1_t v0 = __riscv_vle32_v_i32m1(p, vl);
                            vint32m1_t v1 = __riscv_vle32_v_i32m1(p + 1, vl);
                            vint32m1_t v2 = __riscv_vle32_v_i32m1(p + 2, vl);
                            sumv = __riscv_vadd_vv_i32m1(sumv, v0, vl);
                            sumv = __riscv_vadd_vv_i32m1(sumv, v1, vl);
                            sumv = __riscv_vadd_vv_i32m1(sumv, v2, vl);
                        }

                        if (sr + 1 < rows)
                        {
                            const int32_t *p = src32 + (sr + 1) * cols + sc - 1;
                            vint32m1_t v0 = __riscv_vle32_v_i32m1(p, vl);
                            vint32m1_t v1 = __riscv_vle32_v_i32m1(p + 1, vl);
                            vint32m1_t v2 = __riscv_vle32_v_i32m1(p + 2, vl);
                            sumv = __riscv_vadd_vv_i32m1(sumv, v0, vl);
                            sumv = __riscv_vadd_vv_i32m1(sumv, v1, vl);
                            sumv = __riscv_vadd_vv_i32m1(sumv, v2, vl);
                        }

                        vint32m1_t avgv = __riscv_vdiv_vx_i32m1(sumv, count, vl);

                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        vuint32m1_t vlast = __riscv_vmv_v_x_u32m1((uint32_t)(vl - 1), vl);
                        vuint32m1_t vrev = __riscv_vsub_vv_u32m1(vlast, vid, vl);
                        vint32m1_t avgv_rev = __riscv_vrgather_vv_i32m1(avgv, vrev, vl);

                        int mirror_base = bc + (cur_w - c - (int)vl);
                        __riscv_vse32_v_i32m1(dst32 + row_base_dst + mirror_base, avgv_rev, vl);

                        c += (int)vl;
                    }

                    for (int c2 = c_vec_end + 1; c2 < cur_w; ++c2)
                    {
                        int sc2 = bc + c2;
                        long sum = 0;
                        int count2 = 0;

                        for (int dr = -1; dr <= 1; ++dr)
                        {
                            int nr = sr + dr;
                            if (nr < 0 || nr >= rows)
                            {
                                continue;
                            }

                            for (int dc = -1; dc <= 1; ++dc)
                            {
                                int nc = sc2 + dc;
                                if (nc < 0 || nc >= cols)
                                {
                                    continue;
                                }

                                sum += src[nr * cols + nc];
                                ++count2;
                            }
                        }

                        int mirrored_c2 = bc + (cur_w - 1 - c2);
                        dst32[row_base_dst + mirrored_c2] = (int32_t)(sum / count2);
                    }
                }
                else
                {
                    for (int c = 0; c < cur_w; ++c)
                    {
                        int sc = bc + c;
                        long sum = 0;
                        int count = 0;

                        for (int dr = -1; dr <= 1; ++dr)
                        {
                            int nr = sr + dr;
                            if (nr < 0 || nr >= rows)
                            {
                                continue;
                            }

                            for (int dc = -1; dc <= 1; ++dc)
                            {
                                int nc = sc + dc;
                                if (nc < 0 || nc >= cols)
                                {
                                    continue;
                                }

                                sum += src[nr * cols + nc];
                                ++count;
                            }
                        }

                        int mirrored_c = bc + (cur_w - 1 - c);
                        dst32[row_base_dst + mirrored_c] = (int32_t)(sum / count);
                    }
                }
            }
        }
    }
}

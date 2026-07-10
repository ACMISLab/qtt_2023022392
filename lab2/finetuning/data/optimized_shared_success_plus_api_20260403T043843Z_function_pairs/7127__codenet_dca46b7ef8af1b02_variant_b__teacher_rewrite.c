/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7127
 * Dataset record id: teacher::codenet_dca46b7ef8af1b02_variant_b::grounded_direct_v1
 * sample_id: codenet_dca46b7ef8af1b02_variant_b
 * split: val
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
unsigned long long smooth_block_hash(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols)
    {
        return 0ULL;
    }

    if (block_h <= 0)
    {
        block_h = 1;
    }
    if (block_w <= 0)
    {
        block_w = 1;
    }

    unsigned long long signature = 1469598103934665603ULL;
    int br = 0;

    while (br < rows)
    {
        int r_limit = br + block_h;
        if (r_limit > rows)
        {
            r_limit = rows;
        }

        int bc = 0;
        while (bc < cols)
        {
            int c_limit = bc + block_w;
            if (c_limit > cols)
            {
                c_limit = cols;
            }

            int r = br;
            while (r < r_limit)
            {
                int base = r * stride;
                int c = bc;

                while (c < c_limit)
                {
                    int idx = base + c;
                    int sum = src[idx];
                    int count = 1;

                    if (r > 0)
                    {
                        sum += src[idx - stride];
                        count++;
                    }
                    if (r + 1 < rows)
                    {
                        sum += src[idx + stride];
                        count++;
                    }
                    if (c > 0)
                    {
                        sum += src[idx - 1];
                        count++;
                    }
                    if (c + 1 < cols)
                    {
                        sum += src[idx + 1];
                        count++;
                    }

                    int smoothed = sum / count;
                    dst[idx] = smoothed;

                    unsigned long long mixed = (unsigned long long)(unsigned int)(smoothed ^ ((r + 1) * 131 + (c + 1) * 17));
                    signature = mixed + (signature << 6) + (signature << 16) - signature;

                    c++;
                }

                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }

    return signature;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long smooth_block_hash(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols)
    {
        return 0ULL;
    }

    if (block_h <= 0)
    {
        block_h = 1;
    }
    if (block_w <= 0)
    {
        block_w = 1;
    }

    unsigned long long signature = 1469598103934665603ULL;
    const unsigned long long P = 65599ULL;
    enum
    {
        MAX_VL = 256
    };
    unsigned long powP[MAX_VL + 1];
    powP[0] = 1UL;
    for (int pi = 1; pi <= MAX_VL; ++pi)
    {
        powP[pi] = powP[pi - 1] * P;
    }
    int br = 0;

    while (br < rows)
    {
        int r_limit = br + block_h;
        if (r_limit > rows)
        {
            r_limit = rows;
        }

        int bc = 0;
        while (bc < cols)
        {
            int c_limit = bc + block_w;
            if (c_limit > cols)
            {
                c_limit = cols;
            }

            int r = br;
            while (r < r_limit)
            {
                int base = r * stride;
                int c = bc;

                if (r > 0 && r + 1 < rows)
                {
                    int vec_start = c;
                    if (vec_start < 1)
                    {
                        vec_start = 1;
                    }

                    int vec_end = c_limit;
                    int right_edge = cols - 1;
                    if (vec_end > right_edge)
                    {
                        vec_end = right_edge;
                    }

                    while (c < vec_start)
                    {
                        int idx = base + c;
                        int sum = src[idx];
                        int count = 1;

                        sum += src[idx - stride];
                        count++;
                        sum += src[idx + stride];
                        count++;

                        if (c > 0)
                        {
                            sum += src[idx - 1];
                            count++;
                        }
                        if (c + 1 < cols)
                        {
                            sum += src[idx + 1];
                            count++;
                        }

                        int smoothed = sum / count;
                        dst[idx] = smoothed;

                        unsigned long long mixed =
                            (unsigned long long)(unsigned int)(smoothed ^ ((r + 1) * 131 + (c + 1) * 17));
                        signature = mixed + (signature << 6) + (signature << 16) - signature;
                        c++;
                    }

                    while (c < vec_end)
                    {
                        size_t want = (size_t)(vec_end - c);
                        if (want > (size_t)MAX_VL)
                        {
                            want = (size_t)MAX_VL;
                        }
                        size_t vl = __riscv_vsetvl_e64m2(want);

                        const int *p = src + base + c;
                        int *pdst = dst + base + c;

                        vint32m1_t v_center = __riscv_vle32_v_i32m1(p, vl);
                        vint32m1_t v_up = __riscv_vle32_v_i32m1(p - stride, vl);
                        vint32m1_t v_down = __riscv_vle32_v_i32m1(p + stride, vl);
                        vint32m1_t v_left = __riscv_vle32_v_i32m1(p - 1, vl);
                        vint32m1_t v_right = __riscv_vle32_v_i32m1(p + 1, vl);

                        vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, v_up, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

                        vint32m1_t v_smoothed = __riscv_vdiv_vx_i32m1(v_sum, 5, vl);
                        __riscv_vse32_v_i32m1(pdst, v_smoothed, vl);

                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        uint32_t base_const = (uint32_t)((r + 1) * 131 + (c + 1) * 17);
                        vuint32m1_t vconst =
                            __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, 17u, vl), base_const, vl);
                        vuint32m1_t vmixed =
                            __riscv_vxor_vv_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(v_smoothed), vconst, vl);

                        vuint32m1_t vlenm1 = __riscv_vmv_v_x_u32m1((uint32_t)(vl - 1), vl);
                        vuint32m1_t ridx = __riscv_vsub_vv_u32m1(vlenm1, vid, vl);
                        vuint32m1_t vmixed_rev = __riscv_vrgather_vv_u32m1(vmixed, ridx, vl);

                        vuint64m2_t vmixed64 = __riscv_vzext_vf2_u64m2(vmixed_rev, vl);
                        vuint64m2_t vweights = __riscv_vle64_v_u64m2(powP, vl);
                        vuint64m2_t vprod = __riscv_vmul_vv_u64m2(vmixed64, vweights, vl);
                        vuint64m1_t vsum =
                            __riscv_vredsum_vs_u64m2_u64m1(vprod, __riscv_vmv_v_x_u64m1(0UL, vl), vl);
                        unsigned long long chunk_sum = (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vsum);

                        signature = signature * powP[vl] + chunk_sum;
                        c += (int)vl;
                    }
                }

                while (c < c_limit)
                {
                    int idx = base + c;
                    int sum = src[idx];
                    int count = 1;

                    if (r > 0)
                    {
                        sum += src[idx - stride];
                        count++;
                    }
                    if (r + 1 < rows)
                    {
                        sum += src[idx + stride];
                        count++;
                    }
                    if (c > 0)
                    {
                        sum += src[idx - 1];
                        count++;
                    }
                    if (c + 1 < cols)
                    {
                        sum += src[idx + 1];
                        count++;
                    }

                    int smoothed = sum / count;
                    dst[idx] = smoothed;

                    unsigned long long mixed =
                        (unsigned long long)(unsigned int)(smoothed ^ ((r + 1) * 131 + (c + 1) * 17));
                    signature = mixed + (signature << 6) + (signature << 16) - signature;

                    c++;
                }

                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }

    return signature;
}

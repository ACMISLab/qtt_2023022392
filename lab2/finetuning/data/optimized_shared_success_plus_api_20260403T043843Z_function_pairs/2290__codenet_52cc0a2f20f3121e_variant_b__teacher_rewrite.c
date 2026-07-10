/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2290
 * Dataset record id: teacher::codenet_52cc0a2f20f3121e_variant_b::grounded_direct_v1
 * sample_id: codenet_52cc0a2f20f3121e_variant_b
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
void blocked_neighborhood_accumulate(const int *src, int rows, int cols, int block_size, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) return;
    if (block_size < 1) block_size = 1;

    int br = 0;
    while (br < rows)
    {
        int bc = 0;
        int r_stop = br + block_size;
        if (r_stop > rows) r_stop = rows;

        while (bc < cols)
        {
            int c_stop = bc + block_size;
            if (c_stop > cols) c_stop = cols;

            int r = br;
            while (r < r_stop)
            {
                int c = bc;
                while (c < c_stop)
                {
                    int sum = 0;
                    int rr = r - 1;
                    while (rr <= r + 1)
                    {
                        if (rr >= 0 && rr < rows)
                        {
                            int cc = c - 1;
                            while (cc <= c + 1)
                            {
                                if (cc >= 0 && cc < cols)
                                {
                                    sum += src[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    dst[r * cols + c] = sum;
                    c++;
                }
                r++;
            }

            bc += block_size;
        }

        br += block_size;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighborhood_accumulate(const int *src, int rows, int cols, int block_size, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) return;
    if (block_size < 1) block_size = 1;

    int br = 0;
    while (br < rows)
    {
        int bc = 0;
        int r_stop = br + block_size;
        if (r_stop > rows) r_stop = rows;

        while (bc < cols)
        {
            int c_stop = bc + block_size;
            if (c_stop > cols) c_stop = cols;

            int r = br;
            while (r < r_stop)
            {
                int c = bc;
                int row_base = r * cols;
                int interior_row = (r > 0 && r + 1 < rows);

                if (interior_row)
                {
                    int vec_start = bc < 1 ? 1 : bc;
                    int vec_end = c_stop > (cols - 1) ? (cols - 1) : c_stop;
                    const int *up_row = src + (r - 1) * cols;
                    const int *md_row = src + r * cols;
                    const int *dn_row = src + (r + 1) * cols;
                    int *dst_row = dst + row_base;

                    while (c < vec_start)
                    {
                        int sum = 0;
                        int rr = r - 1;
                        while (rr <= r + 1)
                        {
                            if (rr >= 0 && rr < rows)
                            {
                                int cc = c - 1;
                                while (cc <= c + 1)
                                {
                                    if (cc >= 0 && cc < cols)
                                    {
                                        sum += src[rr * cols + cc];
                                    }
                                    cc++;
                                }
                            }
                            rr++;
                        }
                        dst[row_base + c] = sum;
                        c++;
                    }

                    while (c < vec_end)
                    {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                        const int *up = up_row + c;
                        const int *md = md_row + c;
                        const int *dn = dn_row + c;

                        vint32m1_t upc = __riscv_vle32_v_i32m1(up, vl);
                        vint32m1_t upl = __riscv_vslide1up_vx_i32m1(upc, up[-1], vl);
                        vint32m1_t upr = __riscv_vslide1down_vx_i32m1(upc, up[vl], vl);
                        vint32m1_t sumv =
                            __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(upl, upc, vl), upr, vl);

                        vint32m1_t mdc = __riscv_vle32_v_i32m1(md, vl);
                        vint32m1_t mdl = __riscv_vslide1up_vx_i32m1(mdc, md[-1], vl);
                        vint32m1_t mdr = __riscv_vslide1down_vx_i32m1(mdc, md[vl], vl);
                        vint32m1_t mdsum =
                            __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(mdl, mdc, vl), mdr, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, mdsum, vl);

                        vint32m1_t dnc = __riscv_vle32_v_i32m1(dn, vl);
                        vint32m1_t dnl = __riscv_vslide1up_vx_i32m1(dnc, dn[-1], vl);
                        vint32m1_t dnr = __riscv_vslide1down_vx_i32m1(dnc, dn[vl], vl);
                        vint32m1_t dnsum =
                            __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(dnl, dnc, vl), dnr, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, dnsum, vl);

                        __riscv_vse32_v_i32m1(dst_row + c, sumv, vl);
                        c += (int)vl;
                    }
                }

                while (c < c_stop)
                {
                    int sum = 0;
                    int rr = r - 1;
                    while (rr <= r + 1)
                    {
                        if (rr >= 0 && rr < rows)
                        {
                            int cc = c - 1;
                            while (cc <= c + 1)
                            {
                                if (cc >= 0 && cc < cols)
                                {
                                    sum += src[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }
                    dst[row_base + c] = sum;
                    c++;
                }

                r++;
            }

            bc += block_size;
        }

        br += block_size;
    }
}

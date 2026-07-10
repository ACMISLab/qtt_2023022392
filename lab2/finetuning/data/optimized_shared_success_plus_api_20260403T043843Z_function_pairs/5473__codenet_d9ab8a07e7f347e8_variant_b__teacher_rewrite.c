/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5473
 * Dataset record id: teacher::codenet_d9ab8a07e7f347e8_variant_b::grounded_direct_v1
 * sample_id: codenet_d9ab8a07e7f347e8_variant_b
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
unsigned long long matrix_block_neighborhood_hash(const int *matrix, int rows, int cols, int stride, int block_rows, int block_cols)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols || block_rows <= 0 || block_cols <= 0)
    {
        return 0ull;
    }

    unsigned long long hash = 5381ull;
    int br = 0;
    while (br < rows)
    {
        int r_stop = br + block_rows;
        if (r_stop > rows)
        {
            r_stop = rows;
        }

        int bc = 0;
        while (bc < cols)
        {
            int c_stop = bc + block_cols;
            if (c_stop > cols)
            {
                c_stop = cols;
            }

            int r = br;
            while (r < r_stop)
            {
                int c = bc;
                while (c < c_stop)
                {
                    long long neighborhood = 0;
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
                                    neighborhood += (long long)matrix[rr * stride + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    long long pos_tag = (long long)(r + 1) * 131ll + (long long)(c + 1) * 17ll;
                    unsigned long long mixed = (unsigned long long)(neighborhood ^ pos_tag);
                    hash = ((hash << 5) + hash) + mixed;
                    c++;
                }
                r++;
            }

            bc += block_cols;
        }

        br += block_rows;
    }

    return hash;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long matrix_block_neighborhood_hash(const int *matrix, int rows, int cols, int stride, int block_rows, int block_cols)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols || block_rows <= 0 || block_cols <= 0)
    {
        return 0ull;
    }

    unsigned long long hash = 5381ull;
    int br = 0;
    while (br < rows)
    {
        int r_stop = br + block_rows;
        if (r_stop > rows)
        {
            r_stop = rows;
        }

        int bc = 0;
        while (bc < cols)
        {
            int c_stop = bc + block_cols;
            if (c_stop > cols)
            {
                c_stop = cols;
            }

            int r = br;
            while (r < r_stop)
            {
                int c = bc;
                int interior_start = (c < 1) ? 1 : c;
                int interior_end = (c_stop < (cols - 1)) ? c_stop : (cols - 1);

                if (r > 0 && (r + 1) < rows && interior_start < interior_end)
                {
                    while (c < interior_start)
                    {
                        long long neighborhood = 0;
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
                                        neighborhood += (long long)matrix[rr * stride + cc];
                                    }
                                    cc++;
                                }
                            }
                            rr++;
                        }

                        long long pos_tag = (long long)(r + 1) * 131ll + (long long)(c + 1) * 17ll;
                        unsigned long long mixed = (unsigned long long)(neighborhood ^ pos_tag);
                        hash = ((hash << 5) + hash) + mixed;
                        c++;
                    }

                    while (c < interior_end)
                    {
                        int c_start = c;
                        int c_end = interior_end;
                        int end = c_end;
                        unsigned long long pow33N = 1ull;
                        long long row_tag = (long long)(r + 1) * 131ll;

                        size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
                        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

                        while (end > c_start)
                        {
                            size_t vl = __riscv_vsetvl_e64m1((size_t)(end - c_start));
                            int start = end - (int)vl;
                            size_t span = vl + 2;

                            int64_t row_up[span];
                            int64_t row_mid[span];
                            int64_t row_dn[span];

                            for (size_t j = 0; j < span; ++j)
                            {
                                int cc = start - 1 + (int)j;
                                row_up[j] = (int64_t)matrix[(r - 1) * stride + cc];
                                row_mid[j] = (int64_t)matrix[r * stride + cc];
                                row_dn[j] = (int64_t)matrix[(r + 1) * stride + cc];
                            }

                            vint64m1_t up_l = __riscv_vle64_v_i64m1(row_up, vl);
                            vint64m1_t up_m = __riscv_vle64_v_i64m1(row_up + 1, vl);
                            vint64m1_t up_r = __riscv_vle64_v_i64m1(row_up + 2, vl);

                            vint64m1_t md_l = __riscv_vle64_v_i64m1(row_mid, vl);
                            vint64m1_t md_m = __riscv_vle64_v_i64m1(row_mid + 1, vl);
                            vint64m1_t md_r = __riscv_vle64_v_i64m1(row_mid + 2, vl);

                            vint64m1_t dn_l = __riscv_vle64_v_i64m1(row_dn, vl);
                            vint64m1_t dn_m = __riscv_vle64_v_i64m1(row_dn + 1, vl);
                            vint64m1_t dn_r = __riscv_vle64_v_i64m1(row_dn + 2, vl);

                            vint64m1_t sum = __riscv_vadd_vv_i64m1(up_l, up_m, vl);
                            sum = __riscv_vadd_vv_i64m1(sum, up_r, vl);
                            sum = __riscv_vadd_vv_i64m1(sum, md_l, vl);
                            sum = __riscv_vadd_vv_i64m1(sum, md_m, vl);
                            sum = __riscv_vadd_vv_i64m1(sum, md_r, vl);
                            sum = __riscv_vadd_vv_i64m1(sum, dn_l, vl);
                            sum = __riscv_vadd_vv_i64m1(sum, dn_m, vl);
                            sum = __riscv_vadd_vv_i64m1(sum, dn_r, vl);

                            int64_t pos_buf[vl];
                            for (size_t j = 0; j < vl; ++j)
                            {
                                int cc = start + (int)j;
                                pos_buf[j] = row_tag + (long long)(cc + 1) * 17ll;
                            }
                            vint64m1_t vpos = __riscv_vle64_v_i64m1(pos_buf, vl);
                            vint64m1_t vmixed = __riscv_vxor_vv_i64m1(sum, vpos, vl);

                            unsigned long long pow33[vl + 1];
                            pow33[0] = 1ull;
                            for (size_t j = 1; j <= vl; ++j)
                            {
                                pow33[j] = pow33[j - 1] * 33ull;
                            }

                            int64_t weight_buf[vl];
                            for (size_t j = 0; j < vl; ++j)
                            {
                                unsigned long long w = pow33N * pow33[vl - 1 - j];
                                __builtin_memcpy(&weight_buf[j], &w, sizeof(w));
                            }
                            pow33N *= pow33[vl];

                            vint64m1_t vweights = __riscv_vle64_v_i64m1(weight_buf, vl);
                            vint64m1_t vprod = __riscv_vmul_vv_i64m1(vmixed, vweights, vl);
                            vacc = __riscv_vadd_vv_i64m1(vacc, vprod, vl);

                            end = start;
                        }

                        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
                        int64_t partial[1];
                        __riscv_vse64_v_i64m1(partial, vred, 1);
                        hash = hash * pow33N + (unsigned long long)partial[0];

                        c = c_end;
                    }
                }

                while (c < c_stop)
                {
                    long long neighborhood = 0;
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
                                    neighborhood += (long long)matrix[rr * stride + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    long long pos_tag = (long long)(r + 1) * 131ll + (long long)(c + 1) * 17ll;
                    unsigned long long mixed = (unsigned long long)(neighborhood ^ pos_tag);
                    hash = ((hash << 5) + hash) + mixed;
                    c++;
                }

                r++;
            }

            bc += block_cols;
        }

        br += block_rows;
    }

    return hash;
}

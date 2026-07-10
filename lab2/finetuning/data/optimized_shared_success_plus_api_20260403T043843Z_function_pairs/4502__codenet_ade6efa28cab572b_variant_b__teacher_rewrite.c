/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4502
 * Dataset record id: teacher::codenet_ade6efa28cab572b_variant_b::grounded_direct_v1
 * sample_id: codenet_ade6efa28cab572b_variant_b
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
int max_unique_block_sum_u8(const unsigned char *matrix, int rows, int cols, int block_h, int block_w)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0)
        return 0;
    if (block_h > rows || block_w > cols)
        return 0;

    int best_sum = 0;
    int br = 0;

    while (br <= rows - block_h)
    {
        int bc = 0;
        while (bc <= cols - block_w)
        {
            int counter[256];
            int k = 0;
            while (k < 256)
            {
                counter[k] = 0;
                k++;
            }

            int start = 0;
            int end = 0;
            int cur_sum = 0;
            int block_best = 0;
            int block_size = block_h * block_w;

            while (end < block_size)
            {
                int er = br + end / block_w;
                int ec = bc + end % block_w;
                unsigned char v = matrix[er * cols + ec];

                if (counter[(int)v] == 0)
                {
                    counter[(int)v] = 1;
                    cur_sum += (int)v;
                    end++;
                }
                else
                {
                    if (cur_sum > block_best)
                        block_best = cur_sum;

                    while (start < end)
                    {
                        int sr = br + start / block_w;
                        int sc = bc + start % block_w;
                        unsigned char sv = matrix[sr * cols + sc];

                        counter[(int)sv] = 0;
                        cur_sum -= (int)sv;
                        start++;

                        if (sv == v)
                            break;
                    }
                }
            }

            if (cur_sum > block_best)
                block_best = cur_sum;
            if (block_best > best_sum)
                best_sum = block_best;

            bc++;
        }
        br++;
    }

    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_unique_block_sum_u8(const unsigned char *matrix, int rows, int cols, int block_h, int block_w)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0)
        return 0;
    if (block_h > rows || block_w > cols)
        return 0;

    const size_t vlmax = __riscv_vsetvl_e32m4(256);

    int best_sum = 0;
    int br = 0;

    while (br <= rows - block_h)
    {
        int bc = 0;
        while (bc <= cols - block_w)
        {
            uint8_t present[256];
            for (int i = 0; i < 256;) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(256 - i));
                __riscv_vse8_v_u8m1(present + i, __riscv_vmv_v_x_u8m1((uint8_t)0, vl), vl);
                i += (int)vl;
            }

            uint8_t window[256];
            int head = 0;
            int size = 0;
            int cur_sum = 0;
            int block_best = 0;

            const unsigned char *block_base = matrix + (ptrdiff_t)br * cols + bc;
            for (int r = 0; r < block_h; ++r) {
                const unsigned char *row_ptr = block_base + (ptrdiff_t)r * cols;
                for (int c = 0; c < block_w; ++c) {
                    uint8_t v = row_ptr[c];

                    if (!present[v]) {
                        present[v] = 1;
                        window[(head + size) & 255] = v;
                        size++;
                        cur_sum += (int)v;
                        if (cur_sum > block_best) {
                            block_best = cur_sum;
                        }
                        continue;
                    }

                    if (cur_sum > block_best) {
                        block_best = cur_sum;
                    }

                    int seg1_len = size;
                    int head_to_end = 256 - head;
                    if (seg1_len > head_to_end) {
                        seg1_len = head_to_end;
                    }
                    int seg2_len = size - seg1_len;

                    int pos = -1;
                    {
                        int off = 0;
                        while (off < seg1_len) {
                            size_t vl = __riscv_vsetvl_e8m1((size_t)(seg1_len - off));
                            vuint8m1_t vw = __riscv_vle8_v_u8m1(window + head + off, vl);
                            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vw, v, vl);
                            long ppos = __riscv_vfirst_m_b8(m, vl);
                            if (ppos >= 0) {
                                pos = off + (int)ppos;
                                break;
                            }
                            off += (int)vl;
                        }
                    }
                    if (pos < 0 && seg2_len > 0) {
                        int off = 0;
                        while (off < seg2_len) {
                            size_t vl = __riscv_vsetvl_e8m1((size_t)(seg2_len - off));
                            vuint8m1_t vw = __riscv_vle8_v_u8m1(window + off, vl);
                            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vw, v, vl);
                            long ppos = __riscv_vfirst_m_b8(m, vl);
                            if (ppos >= 0) {
                                pos = seg1_len + off + (int)ppos;
                                break;
                            }
                            off += (int)vl;
                        }
                    }
                    if (pos < 0) {
                        pos = 0;
                    }

                    int remove_count = pos + 1;
                    int rem1 = remove_count;
                    if (rem1 > seg1_len) {
                        rem1 = seg1_len;
                    }
                    int rem2 = remove_count - rem1;

                    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);

                    int off = 0;
                    while (off < rem1) {
                        size_t vl = __riscv_vsetvl_e8m1((size_t)(rem1 - off));
                        vuint8m1_t vvals = __riscv_vle8_v_u8m1(window + head + off, vl);
                        vuint32m4_t vidx = __riscv_vzext_vf4_u32m4(vvals, vl);

                        __riscv_vsuxei32_v_u8m1(present, vidx, __riscv_vmv_v_x_u8m1((uint8_t)0, vl), vl);
                        vacc = __riscv_vadd_vv_u32m4(vacc, vidx, vl);

                        off += (int)vl;
                    }

                    off = 0;
                    while (off < rem2) {
                        size_t vl = __riscv_vsetvl_e8m1((size_t)(rem2 - off));
                        vuint8m1_t vvals = __riscv_vle8_v_u8m1(window + off, vl);
                        vuint32m4_t vidx = __riscv_vzext_vf4_u32m4(vvals, vl);

                        __riscv_vsuxei32_v_u8m1(present, vidx, __riscv_vmv_v_x_u8m1((uint8_t)0, vl), vl);
                        vacc = __riscv_vadd_vv_u32m4(vacc, vidx, vl);

                        off += (int)vl;
                    }

                    const vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, 1);
                    const vuint32m1_t sumv = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero_u32, vlmax);
                    unsigned int sum_removed = __riscv_vmv_x_s_u32m1_u32(sumv);

                    cur_sum -= (int)sum_removed;
                    head = (head + remove_count) & 255;
                    size -= remove_count;

                    present[v] = 1;
                    window[(head + size) & 255] = v;
                    size++;
                    cur_sum += (int)v;
                    if (cur_sum > block_best) {
                        block_best = cur_sum;
                    }
                }
            }

            if (block_best > best_sum)
                best_sum = block_best;

            bc++;
        }
        br++;
    }

    return best_sum;
}

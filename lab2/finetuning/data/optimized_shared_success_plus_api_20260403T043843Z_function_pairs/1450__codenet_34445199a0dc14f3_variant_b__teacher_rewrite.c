/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1450
 * Dataset record id: teacher::codenet_34445199a0dc14f3_variant_b::grounded_direct_v1
 * sample_id: codenet_34445199a0dc14f3_variant_b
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
int build_uppercase_neighborhood_map(const char *matrix, int rows, int cols, int stride, int *out_map)
{
    if (matrix == 0 || out_map == 0 || rows <= 0 || cols <= 0 || stride < cols)
        return 0;

    if (rows == 1 && cols == 1)
    {
        char ch = matrix[0];
        out_map[0] = (ch >= 'A' && ch <= 'Z') ? 1 : 0;
        return out_map[0];
    }

    int mostly_upper_cells = 0;

    for (int r = 0; r < rows; ++r)
    {
        for (int c = 0; c < cols; ++c)
        {
            int upper_count = 0;
            int window_count = 0;

            for (int dr = -1; dr <= 1; ++dr)
            {
                int rr = r + dr;
                if (rr < 0 || rr >= rows)
                    continue;

                const char *row_ptr = matrix + rr * stride;
                for (int dc = -1; dc <= 1; ++dc)
                {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols)
                        continue;

                    char ch = row_ptr[cc];
                    if (ch >= 'A' && ch <= 'Z')
                        upper_count++;
                    window_count++;
                }
            }

            out_map[r * cols + c] = upper_count;
            if (upper_count * 2 >= window_count)
                mostly_upper_cells++;
        }
    }

    return mostly_upper_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_uppercase_neighborhood_map(const char *matrix, int rows, int cols, int stride, int *out_map)
{
    if (matrix == 0 || out_map == 0 || rows <= 0 || cols <= 0 || stride < cols)
        return 0;

    if (rows == 1 && cols == 1) {
        char ch = matrix[0];
        out_map[0] = (ch >= 'A' && ch <= 'Z') ? 1 : 0;
        return out_map[0];
    }

    int mostly_upper_cells = 0;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int upper_count = 0;
                int window_count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows)
                        continue;

                    const char *row_ptr = matrix + rr * stride;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols)
                            continue;

                        char ch = row_ptr[cc];
                        if (ch >= 'A' && ch <= 'Z')
                            upper_count++;
                        window_count++;
                    }
                }

                out_map[r * cols + c] = upper_count;
                if (upper_count * 2 >= window_count)
                    mostly_upper_cells++;
            }
        }
        return mostly_upper_cells;
    }

    int32_t rowbuf0[cols];
    int32_t rowbuf1[cols];
    int32_t rowbuf2[cols];
    int32_t *upper_prev = rowbuf0;
    int32_t *upper_cur = rowbuf1;
    int32_t *upper_next = rowbuf2;

    for (int c = 0; c < cols; ++c) {
        char ch0 = matrix[0 * stride + c];
        char ch1 = matrix[1 * stride + c];
        char ch2 = matrix[2 * stride + c];
        upper_prev[c] = (ch0 >= 'A' && ch0 <= 'Z') ? 1 : 0;
        upper_cur[c] = (ch1 >= 'A' && ch1 <= 'Z') ? 1 : 0;
        upper_next[c] = (ch2 >= 'A' && ch2 <= 'Z') ? 1 : 0;
    }

    for (int c = 0; c < cols; ++c) {
        int upper_count = 0;
        int window_count = 0;

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = 0 + dr;
            if (rr < 0 || rr >= rows)
                continue;

            const char *row_ptr = matrix + rr * stride;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols)
                    continue;

                char ch = row_ptr[cc];
                if (ch >= 'A' && ch <= 'Z')
                    upper_count++;
                window_count++;
            }
        }

        out_map[0 * cols + c] = upper_count;
        if (upper_count * 2 >= window_count)
            mostly_upper_cells++;
    }

    size_t vl = __riscv_vsetvlmax_e32m4();
    vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
    vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
    vint32m4_t vmostly = vzero;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c_edge = 0; c_edge <= cols - 1; c_edge += (cols - 1)) {
            int upper_count = 0;
            int window_count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows)
                    continue;

                const char *row_ptr = matrix + rr * stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c_edge + dc;
                    if (cc < 0 || cc >= cols)
                        continue;

                    char ch = row_ptr[cc];
                    if (ch >= 'A' && ch <= 'Z')
                        upper_count++;
                    window_count++;
                }
            }

            out_map[r * cols + c_edge] = upper_count;
            if (upper_count * 2 >= window_count)
                mostly_upper_cells++;
        }

        for (int c = 1; c < cols - 1; c += (int)vl) {
            vuint32m4_t vcol = __riscv_vadd_vx_u32m4(vid, (uint32_t)c, vl);
            vbool8_t m_in = __riscv_vmsltu_vx_u32m4_b8(vcol, (uint32_t)(cols - 1), vl);

            vint32m4_t p_l = __riscv_vle32_v_i32m4_m(m_in, (const int32_t *)(upper_prev + (c - 1)), vl);
            vint32m4_t p_c = __riscv_vle32_v_i32m4_m(m_in, (const int32_t *)(upper_prev + c), vl);
            vint32m4_t p_r = __riscv_vle32_v_i32m4_m(m_in, (const int32_t *)(upper_prev + (c + 1)), vl);

            vint32m4_t c_l = __riscv_vle32_v_i32m4_m(m_in, (const int32_t *)(upper_cur + (c - 1)), vl);
            vint32m4_t c_c = __riscv_vle32_v_i32m4_m(m_in, (const int32_t *)(upper_cur + c), vl);
            vint32m4_t c_r = __riscv_vle32_v_i32m4_m(m_in, (const int32_t *)(upper_cur + (c + 1)), vl);

            vint32m4_t n_l = __riscv_vle32_v_i32m4_m(m_in, (const int32_t *)(upper_next + (c - 1)), vl);
            vint32m4_t n_c = __riscv_vle32_v_i32m4_m(m_in, (const int32_t *)(upper_next + c), vl);
            vint32m4_t n_r = __riscv_vle32_v_i32m4_m(m_in, (const int32_t *)(upper_next + (c + 1)), vl);

            vint32m4_t sum_p = __riscv_vadd_vv_i32m4(__riscv_vadd_vv_i32m4(p_l, p_c, vl), p_r, vl);
            vint32m4_t sum_c = __riscv_vadd_vv_i32m4(__riscv_vadd_vv_i32m4(c_l, c_c, vl), c_r, vl);
            vint32m4_t sum_n = __riscv_vadd_vv_i32m4(__riscv_vadd_vv_i32m4(n_l, n_c, vl), n_r, vl);

            vint32m4_t upper_count_v = __riscv_vadd_vv_i32m4(__riscv_vadd_vv_i32m4(sum_p, sum_c, vl), sum_n, vl);
            __riscv_vse32_v_i32m4_m(m_in, (int32_t *)out_map + r * cols + c, upper_count_v, vl);

            vbool8_t m_most = __riscv_vmsgt_vx_i32m4_b8(upper_count_v, 4, vl);
            m_most = __riscv_vmand_mm_b8(m_most, m_in, vl);
            vint32m4_t vinc = __riscv_vmerge_vxm_i32m4(vzero, 1, m_most, vl);
            vmostly = __riscv_vadd_vv_i32m4(vmostly, vinc, vl);
        }

        if (r + 2 < rows) {
            int rr = r + 2;
            const char *row_ptr = matrix + rr * stride;
            for (int c = 0; c < cols; ++c) {
                char ch = row_ptr[c];
                upper_prev[c] = (ch >= 'A' && ch <= 'Z') ? 1 : 0;
            }
        } else {
            for (int c = 0; c < cols; ++c)
                upper_prev[c] = 0;
        }

        int32_t *tmp = upper_prev;
        upper_prev = upper_cur;
        upper_cur = upper_next;
        upper_next = tmp;
    }

    for (int c = 0; c < cols; ++c) {
        int upper_count = 0;
        int window_count = 0;

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = (rows - 1) + dr;
            if (rr < 0 || rr >= rows)
                continue;

            const char *row_ptr = matrix + rr * stride;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols)
                    continue;

                char ch = row_ptr[cc];
                if (ch >= 'A' && ch <= 'Z')
                    upper_count++;
                window_count++;
            }
        }

        out_map[(rows - 1) * cols + c] = upper_count;
        if (upper_count * 2 >= window_count)
            mostly_upper_cells++;
    }

    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vmostly, vzero1, vl);
    mostly_upper_cells += __riscv_vmv_x_s_i32m1_i32(vsum);

    return mostly_upper_cells;
}

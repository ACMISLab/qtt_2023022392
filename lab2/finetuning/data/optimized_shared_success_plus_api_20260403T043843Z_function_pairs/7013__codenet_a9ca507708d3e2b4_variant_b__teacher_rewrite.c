/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7013
 * Dataset record id: teacher::codenet_a9ca507708d3e2b4_variant_b::grounded_direct_v1
 * sample_id: codenet_a9ca507708d3e2b4_variant_b
 * split: val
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
int summarize_digit_blocks(int rows, int cols, const int src[rows][cols], int block_h, int block_w, int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return 0;

    int matched_blocks = 0;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            int seen[10];
            for (int i = 0; i < 10; ++i) seen[i] = 0;

            int unique = 0;
            int total = 0;
            int perimeter_sum = 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int v = src[r][c];
                    total += v;

                    if (r == br || r == r_end - 1 || c == bc || c == c_end - 1) {
                        perimeter_sum += v;
                    }

                    int d = v % 10;
                    if (d < 0) d += 10;
                    if (seen[d] == 0) {
                        seen[d] = 1;
                        unique++;
                    }
                }
            }

            int score = total + perimeter_sum + unique * ((r_end - br) + (c_end - bc));

            if (unique == 10 && src[br][bc] == src[r_end - 1][c_end - 1]) {
                matched_blocks++;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    dst[r][c] = score;
                }
            }
        }
    }

    return matched_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_digit_blocks(int rows, int cols, const int src[rows][cols], int block_h, int block_w, int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return 0;

    int matched_blocks = 0;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            int seen[10];
            for (int i = 0; i < 10; ++i) seen[i] = 0;

            int unique = 0;
            int total = 0;
            int perimeter_sum = 0;

            for (int r = br; r < r_end; ++r) {
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
                for (int c = bc; c < c_end; c += (int)vlmax) {
                    size_t rem = (size_t)(c_end - c);
                    uint32_t lanes = (uint32_t)((rem < vlmax) ? rem : vlmax);
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, lanes, vlmax);
                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)&src[r][c], vlmax);
                    v = __riscv_vmerge_vxm_i32m1(v, 0, __riscv_vmnot_m_b32(m, vlmax), vlmax);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
                }
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
                int row_total = __riscv_vmv_x_s_i32m1_i32(red);

                total += row_total;

                if (r == br || r == r_end - 1) {
                    perimeter_sum += row_total;
                } else {
                    perimeter_sum += src[r][bc];
                    if (c_end - bc > 1) perimeter_sum += src[r][c_end - 1];
                }

                for (int cc = bc; cc < c_end; ++cc) {
                    int v = src[r][cc];
                    int d = v % 10;
                    if (d < 0) d += 10;
                    if (seen[d] == 0) {
                        seen[d] = 1;
                        unique++;
                    }
                }
            }

            int score = total + perimeter_sum + unique * ((r_end - br) + (c_end - bc));

            if (unique == 10 && src[br][bc] == src[r_end - 1][c_end - 1]) {
                matched_blocks++;
            }

            for (int r = br; r < r_end; ++r) {
                vint32m1_t vscore = __riscv_vmv_v_x_i32m1(score, vlmax);
                for (int c = bc; c < c_end; c += (int)vlmax) {
                    size_t rem = (size_t)(c_end - c);
                    uint32_t lanes = (uint32_t)((rem < vlmax) ? rem : vlmax);
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, lanes, vlmax);
                    __riscv_vse32_v_i32m1_m(m, (int32_t *)&dst[r][c], vscore, vlmax);
                }
            }
        }
    }

    return matched_blocks;
}

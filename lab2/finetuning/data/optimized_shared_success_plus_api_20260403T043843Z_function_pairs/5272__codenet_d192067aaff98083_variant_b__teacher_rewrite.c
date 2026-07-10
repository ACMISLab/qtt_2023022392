/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5272
 * Dataset record id: teacher::codenet_d192067aaff98083_variant_b::grounded_direct_v1
 * sample_id: codenet_d192067aaff98083_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void prime_power_block_neighborhood(const int *matrix, int rows, int cols, int p, int *power_map, int *score_map) {
    if (matrix == 0 || power_map == 0 || score_map == 0 || rows <= 0 || cols <= 0 || p <= 1) {
        return;
    }

    int block_r = 0;
    while (block_r < rows) {
        int block_c = 0;
        while (block_c < cols) {
            int r = block_r;
            while (r < block_r + 2 && r < rows) {
                int c = block_c;
                while (c < block_c + 2 && c < cols) {
                    int idx = r * cols + c;
                    int value = matrix[idx];
                    int count = 0;

                    while (value != 0 && value % p == 0) {
                        count++;
                        value /= p;
                    }

                    power_map[idx] = count;
                    c++;
                }
                r++;
            }
            block_c += 2;
        }
        block_r += 2;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;
            int score = power_map[idx] * 4;

            if (r > 0) {
                score += power_map[(r - 1) * cols + c];
            }
            if (r + 1 < rows) {
                score += power_map[(r + 1) * cols + c];
            }
            if (c > 0) {
                score += power_map[r * cols + (c - 1)];
            }
            if (c + 1 < cols) {
                score += power_map[r * cols + (c + 1)];
            }

            score_map[idx] = score;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_power_block_neighborhood(const int *matrix, int rows, int cols, int p, int *power_map, int *score_map)
{
    if (matrix == 0 || power_map == 0 || score_map == 0 || rows <= 0 || cols <= 0 || p <= 1) {
        return;
    }

    const int total = rows * cols;
    const int32_t *mat32 = (const int32_t *)matrix;
    int32_t *pow32 = (int32_t *)power_map;

    for (int idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vnum = __riscv_vle32_v_i32m1(mat32 + idx, vl);
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

        for (int iter = 0; iter < 31; ++iter) {
            vbool32_t m_nonzero = __riscv_vmsne_vx_i32m1_b32(vnum, 0, vl);
            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vnum, p, vl);
            vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m = __riscv_vmand_mm_b32(m_nonzero, m_div, vl);

            vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);
            vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(vnum, p, vl);
            vnum = __riscv_vmerge_vvm_i32m1(vnum, vdiv, m, vl);
        }

        __riscv_vse32_v_i32m1(pow32 + idx, vcnt, vl);
        idx += (int)vl;
    }

    if (score_map == power_map) {
        int rr = 0;
        while (rr < rows) {
            int cc = 0;
            while (cc < cols) {
                int idx = rr * cols + cc;
                int score = power_map[idx] * 4;

                if (rr > 0) {
                    score += power_map[(rr - 1) * cols + cc];
                }
                if (rr + 1 < rows) {
                    score += power_map[(rr + 1) * cols + cc];
                }
                if (cc > 0) {
                    score += power_map[rr * cols + (cc - 1)];
                }
                if (cc + 1 < cols) {
                    score += power_map[rr * cols + (cc + 1)];
                }

                score_map[idx] = score;
                cc++;
            }
            rr++;
        }
        return;
    }

    int r = 0;
    while (r < rows) {
        int row_base = r * cols;

        if (cols == 1) {
            int idx = row_base;
            int score = power_map[idx] * 4;
            if (r > 0) {
                score += power_map[idx - cols];
            }
            if (r + 1 < rows) {
                score += power_map[idx + cols];
            }
            score_map[idx] = score;
            r++;
            continue;
        }

        {
            int idx = row_base;
            int score = power_map[idx] * 4;
            if (r > 0) {
                score += power_map[idx - cols];
            }
            if (r + 1 < rows) {
                score += power_map[idx + cols];
            }
            score += power_map[idx + 1];
            score_map[idx] = score;
        }

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(interior_end - c));

            vint32m1_t vcenter = __riscv_vle32_v_i32m1(power_map + row_base + c, vl);
            vint32m1_t vscore = __riscv_vadd_vv_i32m1(vcenter, vcenter, vl);
            vscore = __riscv_vadd_vv_i32m1(vscore, vscore, vl);

            if (r > 0) {
                vint32m1_t vup = __riscv_vle32_v_i32m1(power_map + row_base - cols + c, vl);
                vscore = __riscv_vadd_vv_i32m1(vscore, vup, vl);
            }
            if (r + 1 < rows) {
                vint32m1_t vdown = __riscv_vle32_v_i32m1(power_map + row_base + cols + c, vl);
                vscore = __riscv_vadd_vv_i32m1(vscore, vdown, vl);
            }

            vint32m1_t vleft = __riscv_vle32_v_i32m1(power_map + row_base + c - 1, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(power_map + row_base + c + 1, vl);
            vscore = __riscv_vadd_vv_i32m1(vscore, vleft, vl);
            vscore = __riscv_vadd_vv_i32m1(vscore, vright, vl);

            __riscv_vse32_v_i32m1(score_map + row_base + c, vscore, vl);
            c += (int)vl;
        }

        {
            int idx = row_base + cols - 1;
            int score = power_map[idx] * 4;
            if (r > 0) {
                score += power_map[idx - cols];
            }
            if (r + 1 < rows) {
                score += power_map[idx + cols];
            }
            score += power_map[idx - 1];
            score_map[idx] = score;
        }

        r++;
    }
}

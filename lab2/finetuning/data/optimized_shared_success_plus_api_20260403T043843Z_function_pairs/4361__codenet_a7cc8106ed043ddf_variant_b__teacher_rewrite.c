/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4361
 * Dataset record id: teacher::codenet_a7cc8106ed043ddf_variant_b::grounded_direct_v1
 * sample_id: codenet_a7cc8106ed043ddf_variant_b
 * split: train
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
void compute_prime_density_blocks(const int *matrix, int rows, int cols, unsigned char *prime_mask, int *density) {
    if (!matrix || !prime_mask || !density || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;
        for (int c = 0; c < cols; ++c) {
            int v = matrix[row_off + c];
            unsigned char is_prime = 0;

            if (v == 2) {
                is_prime = 1;
            } else if (v > 2 && (v & 1) != 0) {
                is_prime = 1;
                int d = 3;
                while (d <= v / d) {
                    if (v % d == 0) {
                        is_prime = 0;
                        break;
                    }
                    d += 2;
                }
            }

            prime_mask[row_off + c] = is_prime;
        }
    }

    const int block = 8;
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
                int row_off = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        int nrow_off = nr * cols;

                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            sum += (int)prime_mask[nrow_off + nc];
                        }
                    }

                    density[row_off + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_prime_density_blocks(const int *matrix, int rows, int cols, unsigned char *prime_mask, int *density)
{
    if (!matrix || !prime_mask || !density || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;
        for (int c = 0; c < cols; ++c) {
            int v = matrix[row_off + c];
            unsigned char is_prime = 0;

            if (v == 2) {
                is_prime = 1;
            } else if (v > 2 && (v & 1) != 0) {
                is_prime = 1;
                int d = 3;
                while (d <= v / d) {
                    if (v % d == 0) {
                        is_prime = 0;
                        break;
                    }
                    d += 2;
                }
            }

            prime_mask[row_off + c] = is_prime;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;

        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    int nrow_off = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        sum += (int)prime_mask[nrow_off + nc];
                    }
                }
                density[row_off + c] = sum;
            }
            continue;
        }

        {
            int c = 0;
            int sum = 0;
            int r0 = (r - 1) * cols;
            int r1 = r * cols;
            int r2 = (r + 1) * cols;
            for (int dc = 0; dc <= 1; ++dc) {
                sum += (int)prime_mask[r0 + dc];
                sum += (int)prime_mask[r1 + dc];
                sum += (int)prime_mask[r2 + dc];
            }
            density[row_off + c] = sum;
        }

        {
            int c = cols - 1;
            int sum = 0;
            int r0 = (r - 1) * cols;
            int r1 = r * cols;
            int r2 = (r + 1) * cols;
            for (int dc = -1; dc <= 0; ++dc) {
                sum += (int)prime_mask[r0 + c + dc];
                sum += (int)prime_mask[r1 + c + dc];
                sum += (int)prime_mask[r2 + c + dc];
            }
            density[row_off + c] = sum;
        }

        int r0 = (r - 1) * cols;
        int r1 = r * cols;
        int r2 = (r + 1) * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)((cols - 1) - c));

            const uint8_t *p0 = (const uint8_t *)(prime_mask + r0 + c);
            const uint8_t *p1 = (const uint8_t *)(prime_mask + r1 + c);
            const uint8_t *p2 = (const uint8_t *)(prime_mask + r2 + c);

            vuint8m1_t s = __riscv_vle8_v_u8m1(p0 - 1, vl);
            s = __riscv_vadd_vv_u8m1(s, __riscv_vle8_v_u8m1(p0 + 0, vl), vl);
            s = __riscv_vadd_vv_u8m1(s, __riscv_vle8_v_u8m1(p0 + 1, vl), vl);
            s = __riscv_vadd_vv_u8m1(s, __riscv_vle8_v_u8m1(p1 - 1, vl), vl);
            s = __riscv_vadd_vv_u8m1(s, __riscv_vle8_v_u8m1(p1 + 0, vl), vl);
            s = __riscv_vadd_vv_u8m1(s, __riscv_vle8_v_u8m1(p1 + 1, vl), vl);
            s = __riscv_vadd_vv_u8m1(s, __riscv_vle8_v_u8m1(p2 - 1, vl), vl);
            s = __riscv_vadd_vv_u8m1(s, __riscv_vle8_v_u8m1(p2 + 0, vl), vl);
            s = __riscv_vadd_vv_u8m1(s, __riscv_vle8_v_u8m1(p2 + 1, vl), vl);

            vuint32m4_t s32 = __riscv_vzext_vf4_u32m4(s, vl);
            vint32m4_t outv = __riscv_vreinterpret_v_u32m4_i32m4(s32);
            __riscv_vse32_v_i32m4((int32_t *)(density + row_off + c), outv, vl);

            c += (int)vl;
        }
    }
}

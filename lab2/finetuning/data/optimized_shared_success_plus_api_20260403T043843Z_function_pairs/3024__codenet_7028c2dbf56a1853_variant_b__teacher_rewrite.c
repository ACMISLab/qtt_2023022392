/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3024
 * Dataset record id: teacher::codenet_7028c2dbf56a1853_variant_b::grounded_direct_v1
 * sample_id: codenet_7028c2dbf56a1853_variant_b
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
void build_multiples_heatmap(const unsigned char *seed, int rows, int cols, int *scratch, int *heatmap) {
    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        scratch[i] = 0;
        heatmap[i] = 0;
    }

    for (int r = 2; r < rows; ++r) {
        for (int c = 2; c < cols; ++c) {
            int idx = r * cols + c;
            if (seed[idx] == 0) {
                continue;
            }

            scratch[idx] += 1;

            for (int j = 2, rr = 0; (rr = r * j) < rows; ++j) {
                scratch[rr * cols + c] += 1;
            }

            for (int j = 2, cc = 0; (cc = c * j) < cols; ++j) {
                scratch[r * cols + cc] += 1;
            }
        }
    }

    for (int br = 0; br < rows; br += 8) {
        int r_end = br + 8;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 8) {
            int c_end = bc + 8;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            sum += scratch[nr * cols + nc];
                        }
                    }
                    heatmap[r * cols + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_multiples_heatmap(const unsigned char *seed, int rows, int cols, int *scratch, int *heatmap)
{
    int total = rows * cols;
    for (int i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(scratch + i), vz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(heatmap + i), vz, vl);
        i += (int)vl;
    }

    for (int r = 2; r < rows; ++r) {
        for (int c = 2; c < cols; ++c) {
            int idx = r * cols + c;
            if (seed[idx] == 0) {
                continue;
            }

            scratch[idx] += 1;

            for (int j = 2, rr = 0; (rr = r * j) < rows; ++j) {
                scratch[rr * cols + c] += 1;
            }

            for (int j = 2, cc = 0; (cc = c * j) < cols; ++j) {
                scratch[r * cols + cc] += 1;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        sum += scratch[nr * cols + nc];
                    }
                }
                heatmap[r * cols + c] = sum;
            }
        }
        return;
    }

    {
        const int *row0 = scratch;
        const int *row1 = scratch + cols;

        heatmap[0] = row0[0] + row0[1] + row1[0] + row1[1];
        for (int c = 1; c < cols - 1; ++c) {
            heatmap[c] = row0[c - 1] + row0[c] + row0[c + 1] + row1[c - 1] + row1[c] + row1[c + 1];
        }
        heatmap[cols - 1] = row0[cols - 2] + row0[cols - 1] + row1[cols - 2] + row1[cols - 1];
    }

    {
        int rb = rows - 1;
        const int *rowm1 = scratch + (rb - 1) * cols;
        const int *rowb = scratch + rb * cols;
        int *out = heatmap + rb * cols;

        out[0] = rowm1[0] + rowm1[1] + rowb[0] + rowb[1];
        for (int c = 1; c < cols - 1; ++c) {
            out[c] = rowm1[c - 1] + rowm1[c] + rowm1[c + 1] + rowb[c - 1] + rowb[c] + rowb[c + 1];
        }
        out[cols - 1] = rowm1[cols - 2] + rowm1[cols - 1] + rowb[cols - 2] + rowb[cols - 1];
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *up = scratch + (r - 1) * cols;
        const int *mid = scratch + r * cols;
        const int *dn = scratch + (r + 1) * cols;
        int *out = heatmap + r * cols;

        out[0] = up[0] + up[1] + mid[0] + mid[1] + dn[0] + dn[1];
        out[cols - 1] = up[cols - 2] + up[cols - 1] + mid[cols - 2] + mid[cols - 1] + dn[cols - 2] + dn[cols - 1];

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)(up + c - 1), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(up + c), vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(up + c + 1), vl), vl);

            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(mid + c), vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl), vl);

            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(dn + c - 1), vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(dn + c), vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(dn + c + 1), vl), vl);

            __riscv_vse32_v_i32m1((int32_t *)(out + c), vsum, vl);
            c += (int)vl;
        }
    }
}

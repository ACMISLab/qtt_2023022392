/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1549
 * Dataset record id: teacher::codenet_3760caa9db9c08d1_variant_b::grounded_direct_v1
 * sample_id: codenet_3760caa9db9c08d1_variant_b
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
int mark_stride_and_accumulate(int rows, int cols,
                               const int input[rows][cols],
                               int output[rows][cols],
                               int prime_tag,
                               int non_tag,
                               int block_size) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (block_size <= 0) {
        block_size = 1;
    }

    int total = rows * cols;
    int updates = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r][c] = input[r][c];
        }
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    if (input[r][c] != prime_tag) {
                        continue;
                    }

                    int local_sum = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            local_sum += input[nr][nc];
                        }
                    }

                    if (output[r][c] != local_sum) {
                        output[r][c] = local_sum;
                        ++updates;
                    }

                    int idx = r * cols + c;
                    int stride = (r + 1) + (c + 1);
                    if (stride < 2) {
                        stride = 2;
                    }

                    for (int j = idx + stride; j < total; j += stride) {
                        int rr = j / cols;
                        int cc = j - rr * cols;
                        if (output[rr][cc] != non_tag) {
                            output[rr][cc] = non_tag;
                            ++updates;
                        }
                    }
                }
            }
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_stride_and_accumulate(int rows, int cols,
                               const int input[rows][cols],
                               int output[rows][cols],
                               int prime_tag,
                               int non_tag,
                               int block_size)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (block_size <= 0) {
        block_size = 1;
    }

    int total = rows * cols;
    int updates = 0;

    for (int r = 0; r < rows; ++r) {
        const int32_t *in_row = (const int32_t *)&input[r][0];
        int32_t *out_row = (int32_t *)&output[r][0];
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(in_row + c, vl);
            __riscv_vse32_v_i32m1(out_row + c, v, vl);
            c += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vupdates = __riscv_vmv_v_x_u32m1(0, vlmax);

    int32_t *out_flat = (int32_t *)&output[0][0];

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    if (input[r][c] != prime_tag) {
                        continue;
                    }

                    int local_sum = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            local_sum += input[nr][nc];
                        }
                    }

                    if (output[r][c] != local_sum) {
                        output[r][c] = local_sum;
                        ++updates;
                    }

                    int idx = r * cols + c;
                    int stride = (r + 1) + (c + 1);
                    if (stride < 2) {
                        stride = 2;
                    }

                    int start = idx + stride;
                    if (start >= total) {
                        continue;
                    }

                    ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
                    size_t remaining = (size_t)(total - start + stride - 1) / (size_t)stride;
                    int j = start;

                    while (remaining) {
                        size_t vl = __riscv_vsetvl_e32m1(remaining);
                        vint32m1_t v = __riscv_vlse32_v_i32m1(out_flat + j, stride_bytes, vl);
                        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, non_tag, vl);

                        vupdates = __riscv_vadd_vx_u32m1_m(m, vupdates, 1, vl);
                        vint32m1_t vnon = __riscv_vmv_v_x_i32m1(non_tag, vl);
                        __riscv_vsse32_v_i32m1_m(m, out_flat + j, stride_bytes, vnon, vl);

                        remaining -= vl;
                        j += (int)(vl * (size_t)stride);
                    }
                }
            }
        }
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vupdates, vzero, vlmax);
    uint32_t stride_updates = __riscv_vmv_x_s_u32m1_u32(vsum);

    return updates + (int)stride_updates;
}

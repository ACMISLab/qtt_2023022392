/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2061
 * Dataset record id: teacher::codenet_4a1d4ab0b3f331ab_variant_b::grounded_direct_v1
 * sample_id: codenet_4a1d4ab0b3f331ab_variant_b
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
void prime_weighted_block_stencil(const int *src, int rows, int cols, int *dst, unsigned char *composite)
{
    if (!src || !dst || !composite || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        composite[i] = 0;
    }
    if (total > 0) {
        composite[0] = 1;
    }
    if (total > 1) {
        composite[1] = 1;
    }

    for (int i = 2; i < total; ++i) {
        if (composite[i] == 0) {
            for (int j = i + i; j < total; j += i) {
                composite[j] = 1;
            }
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
                for (int c = bc; c < c_end; ++c) {
                    int acc = 0;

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

                            int idx = nr * cols + nc;
                            if (composite[idx] == 0) {
                                acc += src[idx];
                            } else {
                                acc -= src[idx];
                            }
                        }
                    }

                    dst[r * cols + c] = acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_weighted_block_stencil(const int *src, int rows, int cols, int *dst, unsigned char *composite)
{
    if (!src || !dst || !composite || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        composite[i] = 0;
    }
    if (total > 0) {
        composite[0] = 1;
    }
    if (total > 1) {
        composite[1] = 1;
    }

    for (int i = 2; i <= total / i; ++i) {
        if (composite[i] == 0) {
            for (int j = i * i; j < total; j += i) {
                composite[j] = 1;
            }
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
                int c = bc;

                int interior_start = bc > 1 ? bc : 1;
                int interior_end = c_end < (cols - 1) ? c_end : (cols - 1);

                for (; c < c_end && (r <= 0 || r >= rows - 1 || c < interior_start); ++c) {
                    int acc = 0;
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
                            int idx = nr * cols + nc;
                            int v = src[idx];
                            acc += (composite[idx] == 0) ? v : -v;
                        }
                    }
                    dst[r * cols + c] = acc;
                }

                if (r > 0 && r < rows - 1 && interior_start < interior_end) {
                    int row_m1 = (r - 1) * cols;
                    int row_0 = r * cols;
                    int row_p1 = (r + 1) * cols;

                    if (c < interior_start) {
                        c = interior_start;
                    }

                    while (c < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

                        {
                            vint32m1_t v = __riscv_vle32_v_i32m1(&src[row_m1 + c - 1], vl);
                            vuint8mf4_t comp = __riscv_vle8_v_u8mf4(&composite[row_m1 + c - 1], vl);
                            vbool32_t m0 = __riscv_vmseq_vx_u8mf4_b32(comp, 0, vl);
                            vbool32_t m1 = __riscv_vmsne_vx_u8mf4_b32(comp, 0, vl);
                            acc = __riscv_vadd_vv_i32m1_m(m0, acc, v, vl);
                            acc = __riscv_vsub_vv_i32m1_m(m1, acc, v, vl);
                        }
                        {
                            vint32m1_t v = __riscv_vle32_v_i32m1(&src[row_m1 + c], vl);
                            vuint8mf4_t comp = __riscv_vle8_v_u8mf4(&composite[row_m1 + c], vl);
                            vbool32_t m0 = __riscv_vmseq_vx_u8mf4_b32(comp, 0, vl);
                            vbool32_t m1 = __riscv_vmsne_vx_u8mf4_b32(comp, 0, vl);
                            acc = __riscv_vadd_vv_i32m1_m(m0, acc, v, vl);
                            acc = __riscv_vsub_vv_i32m1_m(m1, acc, v, vl);
                        }
                        {
                            vint32m1_t v = __riscv_vle32_v_i32m1(&src[row_m1 + c + 1], vl);
                            vuint8mf4_t comp = __riscv_vle8_v_u8mf4(&composite[row_m1 + c + 1], vl);
                            vbool32_t m0 = __riscv_vmseq_vx_u8mf4_b32(comp, 0, vl);
                            vbool32_t m1 = __riscv_vmsne_vx_u8mf4_b32(comp, 0, vl);
                            acc = __riscv_vadd_vv_i32m1_m(m0, acc, v, vl);
                            acc = __riscv_vsub_vv_i32m1_m(m1, acc, v, vl);
                        }
                        {
                            vint32m1_t v = __riscv_vle32_v_i32m1(&src[row_0 + c - 1], vl);
                            vuint8mf4_t comp = __riscv_vle8_v_u8mf4(&composite[row_0 + c - 1], vl);
                            vbool32_t m0 = __riscv_vmseq_vx_u8mf4_b32(comp, 0, vl);
                            vbool32_t m1 = __riscv_vmsne_vx_u8mf4_b32(comp, 0, vl);
                            acc = __riscv_vadd_vv_i32m1_m(m0, acc, v, vl);
                            acc = __riscv_vsub_vv_i32m1_m(m1, acc, v, vl);
                        }
                        {
                            vint32m1_t v = __riscv_vle32_v_i32m1(&src[row_0 + c], vl);
                            vuint8mf4_t comp = __riscv_vle8_v_u8mf4(&composite[row_0 + c], vl);
                            vbool32_t m0 = __riscv_vmseq_vx_u8mf4_b32(comp, 0, vl);
                            vbool32_t m1 = __riscv_vmsne_vx_u8mf4_b32(comp, 0, vl);
                            acc = __riscv_vadd_vv_i32m1_m(m0, acc, v, vl);
                            acc = __riscv_vsub_vv_i32m1_m(m1, acc, v, vl);
                        }
                        {
                            vint32m1_t v = __riscv_vle32_v_i32m1(&src[row_0 + c + 1], vl);
                            vuint8mf4_t comp = __riscv_vle8_v_u8mf4(&composite[row_0 + c + 1], vl);
                            vbool32_t m0 = __riscv_vmseq_vx_u8mf4_b32(comp, 0, vl);
                            vbool32_t m1 = __riscv_vmsne_vx_u8mf4_b32(comp, 0, vl);
                            acc = __riscv_vadd_vv_i32m1_m(m0, acc, v, vl);
                            acc = __riscv_vsub_vv_i32m1_m(m1, acc, v, vl);
                        }
                        {
                            vint32m1_t v = __riscv_vle32_v_i32m1(&src[row_p1 + c - 1], vl);
                            vuint8mf4_t comp = __riscv_vle8_v_u8mf4(&composite[row_p1 + c - 1], vl);
                            vbool32_t m0 = __riscv_vmseq_vx_u8mf4_b32(comp, 0, vl);
                            vbool32_t m1 = __riscv_vmsne_vx_u8mf4_b32(comp, 0, vl);
                            acc = __riscv_vadd_vv_i32m1_m(m0, acc, v, vl);
                            acc = __riscv_vsub_vv_i32m1_m(m1, acc, v, vl);
                        }
                        {
                            vint32m1_t v = __riscv_vle32_v_i32m1(&src[row_p1 + c], vl);
                            vuint8mf4_t comp = __riscv_vle8_v_u8mf4(&composite[row_p1 + c], vl);
                            vbool32_t m0 = __riscv_vmseq_vx_u8mf4_b32(comp, 0, vl);
                            vbool32_t m1 = __riscv_vmsne_vx_u8mf4_b32(comp, 0, vl);
                            acc = __riscv_vadd_vv_i32m1_m(m0, acc, v, vl);
                            acc = __riscv_vsub_vv_i32m1_m(m1, acc, v, vl);
                        }
                        {
                            vint32m1_t v = __riscv_vle32_v_i32m1(&src[row_p1 + c + 1], vl);
                            vuint8mf4_t comp = __riscv_vle8_v_u8mf4(&composite[row_p1 + c + 1], vl);
                            vbool32_t m0 = __riscv_vmseq_vx_u8mf4_b32(comp, 0, vl);
                            vbool32_t m1 = __riscv_vmsne_vx_u8mf4_b32(comp, 0, vl);
                            acc = __riscv_vadd_vv_i32m1_m(m0, acc, v, vl);
                            acc = __riscv_vsub_vv_i32m1_m(m1, acc, v, vl);
                        }

                        __riscv_vse32_v_i32m1(&dst[row_0 + c], acc, vl);
                        c += (int)vl;
                    }
                }

                for (; c < c_end; ++c) {
                    int acc = 0;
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
                            int idx = nr * cols + nc;
                            int v = src[idx];
                            acc += (composite[idx] == 0) ? v : -v;
                        }
                    }
                    dst[r * cols + c] = acc;
                }
            }
        }
    }
}

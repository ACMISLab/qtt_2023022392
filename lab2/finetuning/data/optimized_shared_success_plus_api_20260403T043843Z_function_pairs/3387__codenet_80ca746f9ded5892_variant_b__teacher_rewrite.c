/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3387
 * Dataset record id: teacher::codenet_80ca746f9ded5892_variant_b::grounded_direct_v1
 * sample_id: codenet_80ca746f9ded5892_variant_b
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
void prime_neighbor_block_sum(const int *matrix, int rows, int cols, int max_value, unsigned char *composite, int *out) {
    if (!matrix || !composite || !out || rows <= 0 || cols <= 0 || max_value < 2) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        composite[i] = 0;
    }
    composite[0] = 1;
    composite[1] = 1;

    for (int p = 2; p * p <= max_value; ++p) {
        if (!composite[p]) {
            for (int m = p * p; m <= max_value; m += p) {
                composite[m] = 1;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int v = matrix[idx];
            if (v >= 2 && v <= max_value && !composite[v]) {
                int sum = 0;
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                for (int rr = r0; rr <= r1; ++rr) {
                    int base = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += matrix[base + cc];
                    }
                }
                out[idx] = sum;
            } else {
                out[idx] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighbor_block_sum(const int *matrix, int rows, int cols, int max_value, unsigned char *composite, int *out)
{
    if (!matrix || !composite || !out || rows <= 0 || cols <= 0 || max_value < 2) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        composite[i] = 0;
    }
    composite[0] = 1;
    composite[1] = 1;

    for (int p = 2; p * p <= max_value; ++p) {
        if (!composite[p]) {
            for (int m = p * p; m <= max_value; m += p) {
                composite[m] = 1;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;

        {
            int c = 0;
            int idx = row_base + c;
            int v = matrix[idx];
            if (v >= 2 && v <= max_value && !composite[v]) {
                int sum = 0;
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = c;
                int c1 = (cols > 1) ? 1 : 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    int base = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += matrix[base + cc];
                    }
                }
                out[idx] = sum;
            } else {
                out[idx] = 0;
            }
        }

        if (cols > 2) {
            if (r > 0 && r + 1 < rows) {
                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                    const int32_t *row_m1 = (const int32_t *)(matrix + (r - 1) * cols + c - 1);
                    const int32_t *row_0  = (const int32_t *)(matrix + r * cols + c - 1);
                    const int32_t *row_p1 = (const int32_t *)(matrix + (r + 1) * cols + c - 1);

                    vint32m1_t s0 = __riscv_vle32_v_i32m1(row_m1, vl);
                    vint32m1_t s1 = __riscv_vle32_v_i32m1(row_m1 + 1, vl);
                    vint32m1_t s2 = __riscv_vle32_v_i32m1(row_m1 + 2, vl);

                    vint32m1_t t0 = __riscv_vle32_v_i32m1(row_0, vl);
                    vint32m1_t t1 = __riscv_vle32_v_i32m1(row_0 + 1, vl);
                    vint32m1_t t2 = __riscv_vle32_v_i32m1(row_0 + 2, vl);

                    vint32m1_t u0 = __riscv_vle32_v_i32m1(row_p1, vl);
                    vint32m1_t u1 = __riscv_vle32_v_i32m1(row_p1 + 1, vl);
                    vint32m1_t u2 = __riscv_vle32_v_i32m1(row_p1 + 2, vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(s0, s1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, s2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, t0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, t1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, u0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, u1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, u2, vl);

                    vint32m1_t center = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_base + c), vl);

                    vbool32_t mask_ge2 = __riscv_vmsge_vx_i32m1_b32(center, 2, vl);
                    vbool32_t mask_lemax = __riscv_vmsle_vx_i32m1_b32(center, max_value, vl);
                    vbool32_t mask_range = __riscv_vmand_mm_b32(mask_ge2, mask_lemax, vl);

                    vint32m1_t clamped = __riscv_vmax_vx_i32m1(center, 0, vl);
                    clamped = __riscv_vmin_vx_i32m1(clamped, max_value, vl);
                    vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(clamped);

                    vuint8mf4_t comp8 = __riscv_vluxei32_v_u8mf4((const uint8_t *)composite, idx, vl);
                    vuint32m1_t comp32 = __riscv_vzext_vf4_u32m1(comp8, vl);
                    vbool32_t mask_comp0 = __riscv_vmseq_vx_u32m1_b32(comp32, 0, vl);
                    vbool32_t mask_prime = __riscv_vmand_mm_b32(mask_range, mask_comp0, vl);

                    int32_t *out_ptr = (int32_t *)(out + row_base + c);
                    vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1(out_ptr, zeros, vl);
                    __riscv_vse32_v_i32m1_m(mask_prime, out_ptr, sum, vl);

                    c += (int)vl;
                }
            } else {
                for (int c = 1; c < cols - 1; ++c) {
                    int idx = row_base + c;
                    int v = matrix[idx];
                    if (v >= 2 && v <= max_value && !composite[v]) {
                        int sum = 0;
                        int r0 = r;
                        int r1 = (r + 1 < rows) ? (r + 1) : r;
                        if (r > 0) {
                            r0 = r - 1;
                            r1 = r;
                        }
                        int c0 = c - 1;
                        int c1 = c + 1;
                        for (int rr = r0; rr <= r1; ++rr) {
                            int base = rr * cols;
                            for (int cc = c0; cc <= c1; ++cc) {
                                sum += matrix[base + cc];
                            }
                        }
                        out[idx] = sum;
                    } else {
                        out[idx] = 0;
                    }
                }
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            int idx = row_base + c;
            int v = matrix[idx];
            if (v >= 2 && v <= max_value && !composite[v]) {
                int sum = 0;
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = c;
                for (int rr = r0; rr <= r1; ++rr) {
                    int base = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += matrix[base + cc];
                    }
                }
                out[idx] = sum;
            } else {
                out[idx] = 0;
            }
        }
    }
}

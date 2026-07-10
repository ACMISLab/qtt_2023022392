/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4410
 * Dataset record id: teacher::codenet_aa7e7927a1c06d49_variant_b::grounded_direct_v1
 * sample_id: codenet_aa7e7927a1c06d49_variant_b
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
void prime_neighborhood_sum_2d(const int *matrix, int rows, int cols, int max_value, unsigned char *is_composite, int *out_sum) {
    int r, c, i, j;

    if (!matrix || !is_composite || !out_sum || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (i = 0; i <= max_value; ++i) {
        is_composite[i] = 0;
    }
    if (max_value >= 0) {
        is_composite[0] = 1;
    }
    if (max_value >= 1) {
        is_composite[1] = 1;
    }

    for (i = 2; i <= max_value; ++i) {
        if (is_composite[i] == 0) {
            for (j = i + i; j <= max_value; j += i) {
                is_composite[j] = 1;
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int sum = 0;
            int dr, dc;

            for (dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                for (dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    int v;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    v = matrix[nr * cols + nc];
                    if (v >= 2 && v <= max_value && is_composite[v] == 0) {
                        sum += v;
                    }
                }
            }

            out_sum[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighborhood_sum_2d(const int *matrix, int rows, int cols, int max_value, unsigned char *is_composite, int *out_sum)
{
    int i, j;

    if (!matrix || !is_composite || !out_sum || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (i = 0; i <= max_value; ++i) {
        is_composite[i] = 0;
    }
    if (max_value >= 0) {
        is_composite[0] = 1;
    }
    if (max_value >= 1) {
        is_composite[1] = 1;
    }

    for (i = 2; i <= max_value; ++i) {
        if (is_composite[i] == 0) {
            for (j = i + i; j <= max_value; j += i) {
                is_composite[j] = 1;
            }
        }
    }

    {
        int total = rows * cols;
        int idx = 0;
        while (idx < total) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(total - idx));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out_sum + idx, vz, vl);
            idx += (int)vl;
        }
    }

    for (int dr = -1; dr <= 1; ++dr) {
        int r_start = (dr < 0) ? (-dr) : 0;
        int r_end = rows - 1 - ((dr > 0) ? dr : 0);
        if (r_start > r_end) {
            continue;
        }

        for (int dc = -1; dc <= 1; ++dc) {
            int c_start = (dc < 0) ? (-dc) : 0;
            int c_end = cols - 1 - ((dc > 0) ? dc : 0);
            if (c_start > c_end) {
                continue;
            }

            int len = c_end - c_start + 1;

            for (int r = r_start; r <= r_end; ++r) {
                int src_row = r + dr;
                const int *src_ptr = matrix + src_row * cols + (c_start + dc);
                int *dst_ptr = out_sum + r * cols + c_start;

                int off = 0;
                while (off < len) {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(len - off));
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(src_ptr + off, vl);
                    vbool32_t m_ge2 = __riscv_vmsge_vx_i32m1_b32(vsrc, 2, vl);
                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vsrc, max_value, vl);
                    vbool32_t m_in = __riscv_vmand_mm_b32(m_ge2, m_le, vl);

                    vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(vsrc);
                    idx = __riscv_vmerge_vxm_u32m1(idx, 0, __riscv_vmnot_m_b32(m_in, vl), vl);

                    vuint8mf4_t vcomp =
                        __riscv_vloxei32_v_u8mf4_m(m_in, (const uint8_t *)is_composite, idx, vl);
                    vbool32_t m_prime = __riscv_vmseq_vx_u8mf4_b32(vcomp, 0, vl);
                    m_prime = __riscv_vmand_mm_b32(m_prime, m_in, vl);

                    vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vsrc, m_prime, vl);
                    vint32m1_t vdst = __riscv_vle32_v_i32m1(dst_ptr + off, vl);
                    vdst = __riscv_vadd_vv_i32m1(vdst, vadd, vl);
                    __riscv_vse32_v_i32m1(dst_ptr + off, vdst, vl);

                    off += (int)vl;
                }
            }
        }
    }
}

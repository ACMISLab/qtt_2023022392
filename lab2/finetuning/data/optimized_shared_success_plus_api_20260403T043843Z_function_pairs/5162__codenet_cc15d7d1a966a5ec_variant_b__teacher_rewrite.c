/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5162
 * Dataset record id: teacher::codenet_cc15d7d1a966a5ec_variant_b::grounded_direct_v1
 * sample_id: codenet_cc15d7d1a966a5ec_variant_b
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
int mark_heavy_blocks(const int *mat, int rows, int cols, int block_h, int block_w, int min_avg, unsigned char *mask) {
    if (!mat || !mask || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int marked_blocks = 0;
    int total = rows * cols;
    for (int idx = 0; idx < total; ++idx) {
        mask[idx] = 0;
    }

    for (int bi = 0; bi < rows; bi += block_h) {
        int i_end = bi + block_h;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_w) {
            int j_end = bj + block_w;
            if (j_end > cols) {
                j_end = cols;
            }

            long long sum = 0;
            int count = 0;
            for (int i = bi; i < i_end; ++i) {
                int base = i * cols;
                for (int j = bj; j < j_end; ++j) {
                    sum += mat[base + j];
                    count++;
                }
            }

            if (count > 0 && sum >= (long long)min_avg * count) {
                marked_blocks++;
                for (int i = bi; i < i_end; ++i) {
                    int base = i * cols;
                    for (int j = bj; j < j_end; ++j) {
                        mask[base + j] = 1;
                    }
                }
            }
        }
    }

    return marked_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_heavy_blocks(const int *mat, int rows, int cols, int block_h, int block_w, int min_avg, unsigned char *mask)
{
    if (!mat || !mask || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int marked_blocks = 0;
    int total = rows * cols;
    {
        unsigned char *p = mask;
        size_t remaining = (size_t)total;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t v0 = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1(p, v0, vl);
            p += vl;
            remaining -= vl;
        }
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const int vl_i = (int)vlmax;
    const vuint32m1_t v_idu = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t v_zero32 = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int bi = 0; bi < rows; bi += block_h) {
        int i_end = bi + block_h;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_w) {
            int j_end = bj + block_w;
            if (j_end > cols) {
                j_end = cols;
            }

            int width = j_end - bj;
            long long sum = 0;
            int count = width * (i_end - bi);

            {
                vint64m2_t v_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

                for (int i = bi; i < i_end; ++i) {
                    const int *row_ptr = mat + i * cols + bj;
                    int remaining = width;

                    while (remaining >= vl_i) {
                        vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vlmax);
                        vint64m2_t vw = __riscv_vwmul_vx_i64m2(v, 1, vlmax);
                        v_acc = __riscv_vadd_vv_i64m2(v_acc, vw, vlmax);

                        row_ptr += vl_i;
                        remaining -= vl_i;
                    }

                    if (remaining > 0) {
                        vbool32_t m_tail = __riscv_vmsltu_vx_u32m1_b32(v_idu, (uint32_t)remaining, vlmax);
                        vint32m1_t v = __riscv_vle32_v_i32m1_m(m_tail, row_ptr, vlmax);
                        v = __riscv_vmerge_vvm_i32m1(v_zero32, v, m_tail, vlmax);
                        vint64m2_t vw = __riscv_vwmul_vx_i64m2(v, 1, vlmax);
                        v_acc = __riscv_vadd_vv_i64m2(v_acc, vw, vlmax);
                    }
                }

                {
                    const vint64m1_t v_zero64 = __riscv_vmv_v_x_i64m1(0, 1);
                    const vint64m1_t v_red = __riscv_vredsum_vs_i64m2_i64m1(v_acc, v_zero64, vlmax);
                    int64_t sum64 = 0;
                    __riscv_vse64_v_i64m1(&sum64, v_red, 1);
                    sum = (long long)sum64;
                }
            }

            if (count > 0 && sum >= (long long)min_avg * (long long)count) {
                marked_blocks++;
                for (int i = bi; i < i_end; ++i) {
                    unsigned char *row_mask = mask + i * cols + bj;
                    int remaining = width;
                    while (remaining > 0) {
                        size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                        vuint8m1_t v1 = __riscv_vmv_v_x_u8m1(1, vl);
                        __riscv_vse8_v_u8m1(row_mask, v1, vl);
                        row_mask += vl;
                        remaining -= (int)vl;
                    }
                }
            }
        }
    }

    return marked_blocks;
}

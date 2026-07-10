/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6986
 * Dataset record id: teacher::codenet_9e2620a696055e00_variant_b::grounded_direct_v1
 * sample_id: codenet_9e2620a696055e00_variant_b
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
void matrix_neighborhood_histogram(const int *matrix, int rows, int cols, int radius, unsigned int *hist, int hist_size)
{
    if (!matrix || !hist || rows <= 0 || cols <= 0 || hist_size <= 0 || radius < 0) {
        return;
    }

    for (int i = 0; i < hist_size; ++i) {
        hist[i] = 0U;
    }

    if (rows <= 2 * radius || cols <= 2 * radius) {
        return;
    }

    for (int r = radius; r < rows - radius; ++r) {
        for (int c = radius; c < cols - radius; ++c) {
            long long sum = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -radius; dc <= radius; ++dc) {
                    sum += (long long)matrix[base + (c + dc)];
                }
            }

            unsigned long long key;
            if (sum < 0) {
                key = (unsigned long long)(-(sum + 1LL)) + 1ULL;
            } else {
                key = (unsigned long long)sum;
            }

            hist[(int)(key % (unsigned long long)hist_size)] += 1U;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_neighborhood_histogram(const int *matrix, int rows, int cols, int radius, unsigned int *hist, int hist_size)
{
    if (!matrix || !hist || rows <= 0 || cols <= 0 || hist_size <= 0 || radius < 0) {
        return;
    }

    {
        int i = 0;
        while (i < hist_size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(hist_size - i));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(hist + i), vzero, vl);
            i += (int)vl;
        }
    }

    if (rows <= 2 * radius || cols <= 2 * radius) {
        return;
    }

    const int window = 2 * radius + 1;
    const size_t vl32 = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl32);

    for (int r = radius; r < rows - radius; ++r) {
        for (int c = radius; c < cols - radius; ++c) {
            __riscv_vsetvl_e64m2(vl32);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl32);

            for (int dr = -radius; dr <= radius; ++dr) {
                const int32_t *ptr = (const int32_t *)(matrix + (r + dr) * cols + (c - radius));
                int off = 0;

                while (off < window) {
                    unsigned int rem = (unsigned int)(window - off);
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl32);

                    __riscv_vsetvl_e32m1(vl32);
                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m, ptr + off, vl32);

                    __riscv_vsetvl_e64m2(vl32);
                    vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl32);
                    vacc = __riscv_vadd_vv_i64m2_m(m, vacc, v64, vl32);

                    off += (int)vl32;
                }
            }

            __riscv_vsetvl_e64m2(vl32);
            vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl32);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl32);
            long long sum = __riscv_vmv_x_s_i64m1_i64(vred);

            unsigned long long key;
            if (sum < 0) {
                key = (unsigned long long)(-(sum + 1LL)) + 1ULL;
            } else {
                key = (unsigned long long)sum;
            }

            hist[(int)(key % (unsigned long long)hist_size)] += 1U;
        }
    }
}

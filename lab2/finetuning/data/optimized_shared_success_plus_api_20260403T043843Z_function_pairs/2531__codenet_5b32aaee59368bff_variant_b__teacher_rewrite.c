/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2531
 * Dataset record id: teacher::codenet_5b32aaee59368bff_variant_b::grounded_direct_v1
 * sample_id: codenet_5b32aaee59368bff_variant_b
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
long long gcd_neighborhood_accumulate(const int *src, int rows, int cols, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long total = 0;
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[idx] = src[idx];
                total += (long long)dst[idx];
            } else {
                unsigned int g = 0u;
                int dr = -1;
                while (dr <= 1) {
                    int dc = -1;
                    int base = (r + dr) * cols + c;
                    while (dc <= 1) {
                        int v = src[base + dc];
                        unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                        if (g == 0u) {
                            g = u;
                        } else {
                            unsigned int a = g;
                            unsigned int b = u;
                            while (b != 0u) {
                                unsigned int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                        dc++;
                    }
                    dr++;
                }
                dst[idx] = (int)g;
                total += (long long)dst[idx];
            }
            c++;
        }
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long gcd_neighborhood_accumulate(const int *src, int rows, int cols, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[idx] = src[idx];
            } else {
                unsigned int g = 0u;
                for (int dr = -1; dr <= 1; ++dr) {
                    int base = (r + dr) * cols + c;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int v = src[base + dc];
                        unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                        if (g == 0u) {
                            g = u;
                        } else {
                            unsigned int a = g;
                            unsigned int b = u;
                            while (b != 0u) {
                                unsigned int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }
                }
                dst[idx] = (int)g;
            }
        }
    }

    size_t n = (size_t)rows * (size_t)cols;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (size_t i = 0; i < n; i += vlmax) {
        size_t remaining = n - i;
        size_t chunk = (remaining < vlmax) ? remaining : vlmax;
        vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, chunk, vlmax);

        vint32m1_t v = __riscv_vle32_v_i32m1_m(mvalid, (const int32_t *)(dst + i), vlmax);
        v = __riscv_vmerge_vvm_i32m1(vzero32, v, mvalid, vlmax);

        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vlmax);
        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vlmax);
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    int64_t lane0[1];
    __riscv_vse64_v_i64m1(lane0, vred, 1);
    return (long long)lane0[0];
}

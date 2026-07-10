/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2253
 * Dataset record id: teacher::codenet_515ac665644a4735_variant_b::grounded_direct_v1
 * sample_id: codenet_515ac665644a4735_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void prime_masked_neighborhood_average(const float *src, float *dst, unsigned char *mask, int rows, int cols)
{
    int total;
    int i;
    int div;
    int r;
    int c;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    total = rows * cols;

    for (i = 0; i < total; ++i) {
        mask[i] = 1;
        dst[i] = 0.0f;
    }

    if (total > 0) {
        mask[0] = 0;
    }
    if (total > 1) {
        mask[1] = 0;
    }

    for (div = 2; div <= total / div; ++div) {
        if (mask[div] == 0) {
            continue;
        }
        for (i = div; i < total; i += div) {
            mask[i] = 0;
        }
        mask[div] = 1;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            float acc = 0.0f;
            int count = 0;
            int dr;
            int dc;

            if (mask[idx] == 0) {
                continue;
            }

            for (dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    acc += src[nr * cols + nc];
                    ++count;
                }
            }

            dst[idx] = acc / (float)count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_masked_neighborhood_average(const float *src, float *dst, unsigned char *mask, int rows, int cols)
{
    int total;
    int i;
    int div;
    int r;
    int c;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    total = rows * cols;

    for (i = 0; i < total; ++i) {
        mask[i] = 1;
        dst[i] = 0.0f;
    }

    if (total > 0) {
        mask[0] = 0;
    }
    if (total > 1) {
        mask[1] = 0;
    }

    for (div = 2; div <= total / div; ++div) {
        if (mask[div] == 0) {
            continue;
        }
        for (i = div; i < total; i += div) {
            mask[i] = 0;
        }
        mask[div] = 1;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            float acc = 0.0f;
            int count = 0;
            int dr;
            int dc;

            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                continue;
            }
            if (mask[idx] == 0) {
                continue;
            }

            for (dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    acc += src[nr * cols + nc];
                    ++count;
                }
            }

            dst[idx] = acc / (float)count;
        }
    }

    if (rows > 2 && cols > 2) {
        const float inv9 = 1.0f / 9.0f;
        for (r = 1; r < rows - 1; ++r) {
            int interior_end = cols - 1;
            c = 1;
            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                const float *top = src + (r - 1) * cols + c;
                const float *mid = src + r * cols + c;
                const float *bot = src + (r + 1) * cols + c;
                vfloat32m1_t vtl = __riscv_vle32_v_f32m1(top - 1, vl);
                vfloat32m1_t vtm = __riscv_vle32_v_f32m1(top, vl);
                vfloat32m1_t vtr = __riscv_vle32_v_f32m1(top + 1, vl);
                vfloat32m1_t vml = __riscv_vle32_v_f32m1(mid - 1, vl);
                vfloat32m1_t vmm = __riscv_vle32_v_f32m1(mid, vl);
                vfloat32m1_t vmr = __riscv_vle32_v_f32m1(mid + 1, vl);
                vfloat32m1_t vbl = __riscv_vle32_v_f32m1(bot - 1, vl);
                vfloat32m1_t vbm = __riscv_vle32_v_f32m1(bot, vl);
                vfloat32m1_t vbr = __riscv_vle32_v_f32m1(bot + 1, vl);
                vfloat32m1_t vs0 = __riscv_vfadd_vv_f32m1(vtl, vtm, vl);
                vfloat32m1_t vs1 = __riscv_vfadd_vv_f32m1(vtr, vml, vl);
                vfloat32m1_t vs2 = __riscv_vfadd_vv_f32m1(vmm, vmr, vl);
                vfloat32m1_t vs3 = __riscv_vfadd_vv_f32m1(vbl, vbm, vl);
                vfloat32m1_t vs4 = __riscv_vfadd_vv_f32m1(vs0, vs1, vl);
                vfloat32m1_t vs5 = __riscv_vfadd_vv_f32m1(vs2, vs3, vl);
                vfloat32m1_t vs6 = __riscv_vfadd_vv_f32m1(vs4, vs5, vl);
                vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(vs6, vbr, vl);
                vfloat32m1_t vavg = __riscv_vfmul_vf_f32m1(vsum, inv9, vl);
                int idx = r * cols + c;
                vuint8mf4_t vmask = __riscv_vle8_v_u8mf4(mask + idx, vl);
                vbool32_t mprime = __riscv_vmsne_vx_u8mf4_b32(vmask, 0, vl);
                vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(__riscv_vfmv_v_f_f32m1(0.0f, vl), vavg, mprime, vl);
                __riscv_vse32_v_f32m1(dst + idx, vout, vl);
                c += (int)vl;
            }
        }
    }
}
